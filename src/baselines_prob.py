"""Oct 29: probabilistic baselines (Setting A).

 - persistence + sigma by regime (sigma from training residuals, grouped by the regime known at time t)
 - XGBoost / Random Forest + constant sigma (sigma = std of validation residuals; one number)
 - LightGBM quantile regression on DEFAULT_TAUS (residual to setpoint, quantiles sorted to avoid crossing)

Run:  .venv\\Scripts\\python.exe src\\baselines_prob.py --quick   (smoke test)
      .venv\\Scripts\\python.exe src\\baselines_prob.py
"""
import argparse
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from baselines import SETPOINT_COL, _dirs, load_split
from ingest import load_config
from metrics import DEFAULT_TAUS, evaluate_normal, evaluate_quantiles


def sigma_by_regime(resid, regime, min_n=30):
    resid, regime = np.asarray(resid, float), np.asarray(regime)
    glob = float(np.nanstd(resid))
    out = {}
    for r in pd.unique(regime):
        v = resid[(regime == r) & ~np.isnan(resid)]
        out[r] = float(v.std()) if len(v) >= min_n else glob
    return out, glob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test: 30 trees per quantile")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dt, art = _dirs(cfg)
    out = Path(cfg["outputs"]["dir"])
    out.mkdir(exist_ok=True)
    (art / "models").mkdir(parents=True, exist_ok=True)
    (art / "preds").mkdir(parents=True, exist_ok=True)

    tr, va = load_split(cfg, "train"), load_split(cfg, "val")
    Xtr, Xva = tr["X"], va["X"]
    ytr, yva = tr["y"].to_numpy(float), va["y"].to_numpy(float)
    reg = va["meta"]["regime_target"].to_numpy()
    now_tr = tr["meta"]["y_now"].to_numpy(float)
    now_va = va["meta"]["y_now"].to_numpy(float)
    rnow_tr = tr["meta"]["regime_now"].to_numpy()
    rnow_va = va["meta"]["regime_now"].to_numpy()
    sp_tr, sp_va = Xtr[SETPOINT_COL].to_numpy(float), Xva[SETPOINT_COL].to_numpy(float)
    ok = ~np.isnan(now_va)
    n = int(ok.sum())
    tables = []

    def add(name, table):
        table.insert(0, "model", name)
        tables.append(table)

    # 1. persistence + sigma by regime (regime at time t, known when the forecast is made)
    sig, glob = sigma_by_regime(ytr - now_tr, rnow_tr)
    print("persistence sigma by regime at t (train):", {k: round(v, 2) for k, v in sig.items()}, "global", round(glob, 2))
    s_va = np.array([sig.get(r, glob) for r in rnow_va])
    add("persistence + sigma by regime", evaluate_normal(yva[ok], now_va[ok], s_va[ok], regimes=reg[ok]))
    # 1b. persistence + empirical residual quantiles by regime (no Normal assumption)
    taus_p = np.asarray(DEFAULT_TAUS, float)
    res_tr = ytr - now_tr
    glob_q = np.nanquantile(res_tr, taus_p)
    qreg = {}
    for r in pd.unique(rnow_tr):
        v = res_tr[(rnow_tr == r) & ~np.isnan(res_tr)]
        qreg[r] = np.quantile(v, taus_p) if len(v) >= 30 else glob_q
    Qp = now_va[:, None] + np.array([qreg.get(r, glob_q) for r in rnow_va])
    add("persistence + empirical quantiles by regime",
        evaluate_quantiles(yva[ok], Qp[ok], taus=taus_p, regimes=reg[ok]))

    # 2. tree point models + constant sigma
    point = {}
    p1 = art / "preds" / "baselines_val.joblib"
    p2 = art / "preds" / "baselines_point_val.joblib"
    if p1.exists():
        point["XGBoost A, residual to setpoint"] = joblib.load(p1)["val"]["XGBoost A, residual to setpoint"]
    if p2.exists():
        point["Random Forest A, residual to setpoint"] = joblib.load(p2)["val"]["Random Forest A, residual to setpoint"]
    for name, p in point.items():
        s = float(np.std(yva[ok] - p[ok]))
        print(f"{name}: constant sigma {s:.2f} (std of validation residuals)")
        add(f"{name} + constant sigma", evaluate_normal(yva[ok], p[ok], np.full(n, s), regimes=reg[ok]))

    # 3. LightGBM quantile regression, one model per tau
    A, B = Xtr.to_numpy(np.float32), Xva.to_numpy(np.float32)
    rtr, rva = ytr - sp_tr, yva - sp_va
    lc = cfg.get("baselines", {}).get("lgb", {})
    n_est = 30 if args.quick else lc.get("n_estimators", 600)
    taus = np.asarray(DEFAULT_TAUS, float)
    Q, models = np.zeros((len(yva), len(taus))), []
    for j, tau in enumerate(taus):
        t0 = time.time()
        m = lgb.LGBMRegressor(objective="quantile", alpha=float(tau), n_estimators=n_est,
                              learning_rate=lc.get("learning_rate", 0.05), num_leaves=lc.get("num_leaves", 31),
                              min_child_samples=lc.get("min_child_samples", 50), colsample_bytree=0.5,
                              subsample=0.8, subsample_freq=1, random_state=cfg["seed"], n_jobs=-1, verbose=-1)
        m.fit(A, rtr, eval_set=[(B, rva)], callbacks=[lgb.early_stopping(50, verbose=False)])
        Q[:, j] = m.predict(B, num_iteration=m.best_iteration_) + sp_va
        models.append(m)
        print(f"  tau {tau:.3f}: best iteration {m.best_iteration_} ({time.time() - t0:.0f} s)", flush=True)
    crossed = float((np.diff(Q, axis=1) < 0).any(axis=1).mean())
    print(f"rows with crossing quantiles before sorting: {crossed:.3f}")
    Q = np.sort(Q, axis=1)
    add("LightGBM quantile A, residual to setpoint", evaluate_quantiles(yva[ok], Q[ok], taus=taus, regimes=reg[ok]))

    res = pd.concat(tables, ignore_index=True)
    res.to_csv(out / f"baselines_prob_val_dt{dt}.csv", index=False)
    joblib.dump({"lgb_quantiles": models, "taus": taus}, art / "models" / "lgb_quantiles.joblib")
    joblib.dump({"val_q": Q, "taus": taus, "sigma_by_regime": sig, "sigma_global": glob},
                art / "preds" / "baselines_prob_val.joblib")

    prev = out / f"baselines_val_dt{dt}.csv"
    if prev.exists():
        old = pd.read_csv(prev)
        old = old[old["model"] == "persistence + constant sigma"]
        res = pd.concat([old, res], ignore_index=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\nAll columns reported:", [c for c in res.columns if c not in ("model", "group")])
    print("\nOverall (validation):")
    print(res[res["group"] == "all"].drop(columns="group").set_index("model").round(3))
    for col in ("crps", "cov95", "width95"):
        if col in res.columns:
            print(f"\n{col} by regime:")
            print(res.pivot(index="model", columns="group", values=col).round(2))


if __name__ == "__main__":
    main()