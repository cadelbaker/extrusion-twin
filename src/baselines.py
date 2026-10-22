import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from metrics import evaluate_normal, evaluate_point, rmse

SETPOINT_COL = "ST110_VAREx_0_SDickeSoll"

SPACE = {
    "max_depth": [4, 6, 8, 10],
    "learning_rate": [0.03, 0.05, 0.1],
    "subsample": [0.7, 0.9, 1.0],
    "colsample_bytree": [0.5, 0.8, 1.0],
    "min_child_weight": [1, 5, 20],
    "reg_lambda": [1.0, 5.0, 20.0],
}


def _dirs(cfg):
    dt = cfg["horizon"]["delta_t_minutes"]
    return dt, Path(cfg["artifacts"]["dir"]) / f"dt{dt}"


def load_split(cfg, name):
    _, art = _dirs(cfg)
    return joblib.load(art / "splits" / f"{name}.joblib")


def tune_xgb(cfg, Xtr, ytr, Xva, yva, off_tr=None, off_va=None, tag=""):
    """Random search. The model predicts (y - offset); early stopping and selection use validation."""
    c = cfg["baselines"]["xgb"]
    rng = np.random.default_rng(cfg["seed"])
    ytr, yva = np.asarray(ytr, float), np.asarray(yva, float)
    off_tr = np.zeros(len(ytr)) if off_tr is None else np.asarray(off_tr, float)
    off_va = np.zeros(len(yva)) if off_va is None else np.asarray(off_va, float)
    best, rows = None, []
    for i in range(c["n_trials"]):
        params = {k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()}
        t0 = time.time()
        model = xgb.XGBRegressor(
            n_estimators=c["max_rounds"], early_stopping_rounds=c["early_stopping_rounds"],
            tree_method="hist", n_jobs=-1, random_state=cfg["seed"], **params)
        model.fit(Xtr, ytr - off_tr, eval_set=[(Xva, yva - off_va)], verbose=False)
        pred = model.predict(Xva, iteration_range=(0, model.best_iteration + 1)) + off_va
        r = rmse(yva, pred)
        rows.append({"variant": tag, "trial": i, **params, "best_iter": int(model.best_iteration),
                     "val_rmse": round(r, 3), "seconds": round(time.time() - t0, 1)})
        if best is None or r < best[0]:
            best = (r, model, pred)
    print(f"{tag}: best validation RMSE {best[0]:.3f} over {c['n_trials']} trials", flush=True)
    return best[1], best[2], pd.DataFrame(rows)


def run_baselines(cfg):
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
    sp_tr, sp_va = Xtr[SETPOINT_COL].to_numpy(float), Xva[SETPOINT_COL].to_numpy(float)
    ok = ~np.isnan(now_va)                      # same evaluation rows for every model

    sigma = float(np.nanstd(ytr - now_tr))
    print(f"validation rows: {len(yva)}, evaluated: {int(ok.sum())}, persistence sigma (train): {sigma:.2f}")

    # Setting B: the current thickness is an extra feature (missing values replaced by the setpoint)
    nowf_tr = np.where(np.isnan(now_tr), sp_tr, now_tr)
    nowf_va = np.where(np.isnan(now_va), sp_va, now_va)
    XtrB, XvaB = Xtr.assign(y_now=nowf_tr), Xva.assign(y_now=nowf_va)

    m1, p1, t1 = tune_xgb(cfg, Xtr, ytr, Xva, yva, tag="XGBoost A, raw target")
    m2, p2, t2 = tune_xgb(cfg, Xtr, ytr, Xva, yva, sp_tr, sp_va, tag="XGBoost A, residual to setpoint")
    m3, p3, t3 = tune_xgb(cfg, XtrB, ytr, XvaB, yva, nowf_tr, nowf_va, tag="XGBoost B (+y_t), residual to y_t")
    pd.concat([t1, t2, t3]).to_csv(out / f"xgb_trials_dt{dt}.csv", index=False)
    for key, m in (("a_raw", m1), ("a_setpoint", m2), ("b_lag", m3)):
        m.save_model(art / "models" / f"xgb_{key}.json")

    preds = {
        "mean (train)": np.full(len(yva), ytr.mean()),
        "setpoint (SDickeSoll at t)": sp_va,
        "persistence (y_t)": now_va,
        "XGBoost A, raw target": p1,
        "XGBoost A, residual to setpoint": p2,
        "XGBoost B (+y_t), residual to y_t": p3,
    }
    tables = []
    for name, p in preds.items():
        t = evaluate_point(yva[ok], p[ok], regimes=reg[ok])
        t.insert(0, "model", name)
        tables.append(t)
    t = evaluate_normal(yva[ok], now_va[ok], np.full(int(ok.sum()), sigma), regimes=reg[ok])
    t.insert(0, "model", "persistence + constant sigma")
    tables.append(t)
    res = pd.concat(tables, ignore_index=True)
    res.to_csv(out / f"baselines_val_dt{dt}.csv", index=False)
    joblib.dump({"val": preds, "sigma_persistence": sigma}, art / "preds" / "baselines_val.joblib")

    pd.set_option("display.width", 220)
    print("\nOverall (validation):")
    print(res[res["group"] == "all"].set_index("model")[["n", "rmse", "mae", "crps", "cov95", "width95"]].round(3))
    print("\nRMSE by regime:")
    print(res.pivot(index="model", columns="group", values="rmse").round(2))
    print("\nMAE by regime:")
    print(res.pivot(index="model", columns="group", values="mae").round(2))

    unseen = ~np.isin(sp_va, np.unique(sp_tr))
    rows = []
    for name, p in preds.items():
        for lab, m in (("seen", ~unseen & ok), ("unseen", unseen & ok)):
            rows.append({"model": name, "setpoint": lab, "rmse": rmse(yva[m], p[m]) if m.any() else np.nan})
    print("\nRMSE for setpoints seen / unseen in training:")
    print(pd.DataFrame(rows).pivot(index="model", columns="setpoint", values="rmse").round(2))
    print(f"unseen share of evaluated rows: {unseen[ok].mean():.3f}")