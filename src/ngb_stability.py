"""Oct 31: NGBoost stability test with a scaled target and early stopping.

Run: .venv\\Scripts\\python.exe src\\ngb_stability.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ngboost import NGBRegressor
from ngboost.distns import Normal

from baselines import SETPOINT_COL, _dirs, load_split
from ingest import load_config
from metrics import evaluate_normal
from ngb_timing import ranked_features

CONFIGS = [(20000, 50), (20000, 344), (50000, 100)]
MAX_EST = 300


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    tr, va = load_split(cfg, "train"), load_split(cfg, "val")
    Xtr, Xva = tr["X"], va["X"]
    ytr, yva = tr["y"].to_numpy(float), va["y"].to_numpy(float)
    sp_tr, sp_va = Xtr[SETPOINT_COL].to_numpy(float), Xva[SETPOINT_COL].to_numpy(float)
    reg = va["meta"]["regime_target"].to_numpy()
    ok = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
    cols = ranked_features(art, list(Xtr.columns))
    n_train, n_feat = len(Xtr), Xtr.shape[1]
    s = float(np.std(ytr - sp_tr))
    vi = np.where(ok)[0][::4]                      # validation subset used only for early stopping
    print(f"target scale (std of training residual to setpoint): {s:.2f}")

    rows = []
    for n, k in CONFIGS:
        idx = np.linspace(0, n_train - 1, min(n, n_train)).astype(int)
        feats = cols[:min(k, n_feat)]
        A = Xtr.iloc[idx][feats].to_numpy(float)
        B = Xva[feats].to_numpy(float)
        ngb = NGBRegressor(Dist=Normal, n_estimators=MAX_EST, learning_rate=0.04,
                           natural_gradient=True, verbose=False, random_state=cfg["seed"])
        t0 = time.time()
        ngb.fit(A, (ytr[idx] - sp_tr[idx]) / s, X_val=B[vi], Y_val=(yva[vi] - sp_va[vi]) / s,
                early_stopping_rounds=30)
        sec = time.time() - t0
        best = getattr(ngb, "best_val_loss_itr", None)
        d = ngb.pred_dist(B, max_iter=None if best is None else best + 1)
        mu, sigma = d.params["loc"] * s + sp_va, d.params["scale"] * s
        finite = float(np.mean(np.isfinite(sigma) & np.isfinite(mu)))
        t = evaluate_normal(yva[ok], mu[ok], sigma[ok], regimes=reg[ok])
        a = t[t["group"] == "all"].iloc[0]
        rows.append({"rows": len(idx), "features": len(feats), "iterations": len(ngb.base_models),
                     "best_iter": best, "fit_sec": round(sec, 1),
                     "sigma_min": round(float(np.nanmin(sigma)), 3), "sigma_max": round(float(np.nanmax(sigma)), 1),
                     "finite_share": round(finite, 4), "val_crps": round(float(a["crps"]), 3),
                     "val_rmse": round(float(a["rmse"]), 3), "cov95": round(float(a["cov95"]), 3),
                     "width95": round(float(a["width95"]), 1)})
        print(rows[-1], flush=True)

    tab = pd.DataFrame(rows)
    tab.to_csv(Path(cfg["outputs"]["dir"]) / "ngb_stability.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n", tab.to_string(index=False))


if __name__ == "__main__":
    main()