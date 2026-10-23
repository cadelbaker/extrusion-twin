"""Oct 28: Random Forest and ANN point baselines (Setting A, residual to setpoint).

Run:  .venv\\Scripts\\python.exe src\\baselines_point.py            (full)
      .venv\\Scripts\\python.exe src\\baselines_point.py --trials 1  (smoke test)
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

from baselines import SETPOINT_COL, _dirs, load_split
from ingest import load_config
from metrics import evaluate_point, rmse

RF_SPACE = {
    "max_depth": [12, 20, None],
    "min_samples_leaf": [5, 20, 50],
    "max_features": [0.2, 0.33, 0.5],
    "max_samples": [0.3, 0.6],
}
ANN_SPACE = {
    "hidden": [(64,), (128,), (128, 64), (256, 128)],
    "alpha": [1e-5, 1e-4, 1e-3],
    "lr": [1e-3, 3e-4],
    "batch": [256, 512],
}


def pick(space, rng):
    return {k: v[int(rng.integers(len(v)))] for k, v in space.items()}


def tune_rf(cfg, Xtr, rtr, Xva, yva, sp_va, n_trials, n_est):
    rng = np.random.default_rng(cfg["seed"])
    best, rows = None, []
    for i in range(n_trials):
        params = pick(RF_SPACE, rng)
        t0 = time.time()
        model = RandomForestRegressor(n_estimators=n_est, n_jobs=-1,
                                      random_state=cfg["seed"], **params)
        model.fit(Xtr, rtr)
        pred = model.predict(Xva) + sp_va
        r = rmse(yva, pred)
        rows.append({"variant": "RF", "trial": i, **{k: str(v) for k, v in params.items()},
                     "val_rmse": round(r, 3), "seconds": round(time.time() - t0, 1)})
        print(f"  RF trial {i}: val RMSE {r:.3f} ({rows[-1]['seconds']} s)", flush=True)
        if best is None or r < best[0]:
            best = (r, pred)
        del model
    print(f"Random Forest: best validation RMSE {best[0]:.3f} over {n_trials} trials", flush=True)
    return best[1], pd.DataFrame(rows)


def tune_ann(cfg, Ztr, ztr, Zva, yva, sp_va, m, s, n_trials, max_epochs, patience):
    rng = np.random.default_rng(cfg["seed"])
    best, rows = None, []
    for i in range(n_trials):
        params = pick(ANN_SPACE, rng)
        t0 = time.time()
        net = MLPRegressor(hidden_layer_sizes=params["hidden"], alpha=params["alpha"],
                           learning_rate_init=params["lr"], batch_size=params["batch"],
                           random_state=cfg["seed"])
        top, top_ep, top_w, top_pred = np.inf, -1, None, None
        for ep in range(max_epochs):
            net.partial_fit(Ztr, ztr)            # one epoch; stopping is judged on the real validation set
            pred = net.predict(Zva) * s + m + sp_va
            r = rmse(yva, pred)
            if r < top:
                top, top_ep, top_pred = r, ep, pred
                top_w = ([c.copy() for c in net.coefs_], [b.copy() for b in net.intercepts_])
            elif ep - top_ep >= patience:
                break
        net.coefs_, net.intercepts_ = top_w
        rows.append({"variant": "ANN", "trial": i, **{k: str(v) for k, v in params.items()},
                     "best_epoch": top_ep, "val_rmse": round(top, 3),
                     "seconds": round(time.time() - t0, 1)})
        print(f"  ANN trial {i}: val RMSE {top:.3f}, best epoch {top_ep} ({rows[-1]['seconds']} s)", flush=True)
        if best is None or top < best[0]:
            best = (top, top_pred, net)
    print(f"ANN: best validation RMSE {best[0]:.3f} over {n_trials} trials", flush=True)
    return best[1], best[2], pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=None, help="override the number of trials (smoke test)")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dt, art = _dirs(cfg)
    out = Path(cfg["outputs"]["dir"])
    out.mkdir(exist_ok=True)
    (art / "models").mkdir(parents=True, exist_ok=True)
    (art / "preds").mkdir(parents=True, exist_ok=True)

    bc = cfg.get("baselines", {})
    rf_c, ann_c = bc.get("rf", {}), bc.get("ann", {})
    n_rf = args.trials or rf_c.get("n_trials", 8)
    n_ann = args.trials or ann_c.get("n_trials", 8)
    n_est = 20 if args.trials else rf_c.get("n_estimators", 200)
    max_ep = 3 if args.trials else ann_c.get("max_epochs", 60)
    patience = ann_c.get("patience", 8)

    tr, va = load_split(cfg, "train"), load_split(cfg, "val")
    Xtr, Xva = tr["X"], va["X"]
    ytr, yva = tr["y"].to_numpy(float), va["y"].to_numpy(float)
    reg = va["meta"]["regime_target"].to_numpy()
    now_va = va["meta"]["y_now"].to_numpy(float)
    sp_tr, sp_va = Xtr[SETPOINT_COL].to_numpy(float), Xva[SETPOINT_COL].to_numpy(float)
    ok = ~np.isnan(now_va)                          # same evaluation rows as baselines.py
    rtr = ytr - sp_tr                               # residual to setpoint (best XGBoost variant)

    A = Xtr.to_numpy(np.float32)
    B = Xva.to_numpy(np.float32)
    med = np.nanmedian(A, axis=0)
    med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
    print(f"missing feature values: train {int(np.isnan(A).sum())}, val {int(np.isnan(B).sum())} "
          f"(filled with train medians); features: {A.shape[1]}")
    A = np.where(np.isnan(A), med, A)
    B = np.where(np.isnan(B), med, B)

    print("\nRandom Forest")
    p_rf, t_rf = tune_rf(cfg, A, rtr, B, yva, sp_va, n_rf, n_est)

    mu, sd = A.mean(axis=0), A.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd).astype(np.float32)
    Ztr = np.clip((A - mu) / sd, -10, 10)           # clip so startup-spike features cannot blow up the net
    Zva = np.clip((B - mu) / sd, -10, 10)
    m, s = float(rtr.mean()), float(rtr.std())
    print("\nANN (MLP)")
    p_ann, net, t_ann = tune_ann(cfg, Ztr, (rtr - m) / s, Zva, yva, sp_va, m, s, n_ann, max_ep, patience)

    pd.concat([t_rf, t_ann]).to_csv(out / f"point_trials_dt{dt}.csv", index=False)
    joblib.dump({"net": net, "median": med, "mean": mu, "std": sd, "target_mean": m, "target_std": s},
                art / "models" / "ann_a_setpoint.joblib")

    preds = {"Random Forest A, residual to setpoint": p_rf, "ANN A, residual to setpoint": p_ann}
    tables = []
    for name, p in preds.items():
        t = evaluate_point(yva[ok], p[ok], regimes=reg[ok])
        t.insert(0, "model", name)
        tables.append(t)
    res = pd.concat(tables, ignore_index=True)
    res.to_csv(out / f"baselines_point_val_dt{dt}.csv", index=False)
    joblib.dump({"val": preds}, art / "preds" / "baselines_point_val.joblib")

    prev = out / f"baselines_val_dt{dt}.csv"
    allres = pd.concat([pd.read_csv(prev), res], ignore_index=True) if prev.exists() else res
    pd.set_option("display.width", 220)
    print("\nOverall (validation), with the earlier baselines:")
    cols = [c for c in ["n", "rmse", "mae", "crps", "cov95", "width95"] if c in allres.columns]
    print(allres[allres["group"] == "all"].set_index("model")[cols].round(3))
    print("\nRMSE by regime:")
    print(allres.pivot(index="model", columns="group", values="rmse").round(2))
    print("\nMAE by regime:")
    print(allres.pivot(index="model", columns="group", values="mae").round(2))


if __name__ == "__main__":
    main()