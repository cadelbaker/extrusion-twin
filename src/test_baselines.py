"""Score the frozen baseline models on the test split (point + constant sigma).

Run: .venv\\Scripts\\python.exe src\\test_baselines.py
Writes outputs/test_baselines.csv. Normal baselines are turned into the same
21 quantiles as the other models and clipped at 0 before scoring.
"""
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm

from baselines import SETPOINT_COL, _dirs, load_split
from ingest import load_config
from metrics import DEFAULT_TAUS, evaluate_point, evaluate_quantiles
from postprocess import clip_nonneg
from test_eval import check_manifest


def load_xgb(art, name):
    m = xgb.XGBRegressor()
    m.load_model(art / "models" / f"xgb_{name}.json")
    return m


def predict(m, X):
    try:
        bi = m.best_iteration
    except Exception:
        bi = None
    if bi is None:
        return m.predict(X)
    return m.predict(X, iteration_range=(0, bi + 1))


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    check_manifest()
    tr, va, te = (load_split(cfg, n) for n in ("train", "val", "test"))
    taus = np.asarray(DEFAULT_TAUS, float)
    X = te["X"]
    y = te["y"].to_numpy(float)
    ynow = te["meta"]["y_now"].to_numpy(float)
    ok = ~np.isnan(ynow)
    rt = te["meta"]["regime_target"].to_numpy()
    sp = X[SETPOINT_COL].to_numpy(float)
    nowf = np.where(np.isnan(ynow), sp, ynow)
    XB = X.assign(y_now=nowf)

    pa = predict(load_xgb(art, "a_raw"), X)
    ps = predict(load_xgb(art, "a_setpoint"), X) + sp
    pb = predict(load_xgb(art, "b_lag"), XB) + nowf
    point = {"mean (train)": np.full(len(y), float(tr["y"].mean())),
             "setpoint": sp, "persistence (y_t)": ynow,
             "XGBoost A, raw target": pa,
             "XGBoost A, residual to setpoint": ps,
             "XGBoost B (+y_t), residual to y_t": pb}

    base = joblib.load(art / "preds" / "baselines_val.joblib")
    sig_p = float(base["sigma_persistence"])
    yv = va["y"].to_numpy(float)
    okv = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
    pv = base["val"]["XGBoost A, residual to setpoint"]
    sig_x = float(np.std(yv[okv] - pv[okv]))
    z = norm.ppf(taus)[None, :]
    normal = {
        f"persistence + constant sigma ({sig_p:.2f})":
            clip_nonneg(ynow[:, None] + sig_p * z),
        f"XGBoost A, residual to setpoint + constant sigma ({sig_x:.2f})":
            clip_nonneg(ps[:, None] + sig_x * z)}

    tabs = []
    for name, p in point.items():
        t = evaluate_point(y[ok], p[ok], regimes=rt[ok])
        t.insert(0, "model", name)
        tabs.append(t)
    for name, Q in normal.items():
        t = evaluate_quantiles(y[ok], Q[ok], taus=taus, regimes=rt[ok])
        t.insert(0, "model", name)
        tabs.append(t)
    res = pd.concat(tabs, ignore_index=True)
    res.to_csv("outputs/test_baselines.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"TEST SET baselines: {int(ok.sum())} scored rows")
    for col in ("rmse", "mae", "crps", "cov95", "width95"):
        if col in res.columns:
            print(f"\n{col} by regime (test):")
            print(res.pivot(index="model", columns="group",
                            values=col).round(3))


if __name__ == "__main__":
    main()