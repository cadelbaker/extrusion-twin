"""Oct 31: NGBoost variants (minimum leaf size, learning rate) to cure the sigma blow-up.

Run: .venv\\Scripts\\python.exe src\\ngb_variants.py
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from ngboost import NGBRegressor
from ngboost.distns import Normal
from sklearn.tree import DecisionTreeRegressor

from baselines import SETPOINT_COL, _dirs, load_split
from ingest import load_config
from metrics import evaluate_normal
from ngb_timing import ranked_features

warnings.filterwarnings("ignore", category=RuntimeWarning)

# (training rows, features, minimum rows per leaf, learning rate)
VARIANTS = [
    (50000, 100, 20, 0.04),
    (50000, 100, 100, 0.04),
    (50000, 100, 100, 0.02),
    (20000, 50, 100, 0.04),
    (20000, 344, 100, 0.04),
]
MAX_EST = 400


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    tr, va = load_split(cfg, "train"), load_split(cfg, "val")
    Xtr, Xva = tr["X"], va["X"]
    ytr, yva = tr["y"].to_numpy(float), va["y"].to_numpy(float)
    sp_tr = Xtr[SETPOINT_COL].to_numpy(float)
    sp_va = Xva[SETPOINT_COL].to_numpy(float)
    reg = va["meta"]["regime_target"].to_numpy()
    ok = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
    cols = ranked_features(art, list(Xtr.columns))
    n_train = len(Xtr)
    s = float(np.std(ytr - sp_tr))
    vi = np.where(ok)[0][::4]

    rows = []
    for n, k, leaf, lr in VARIANTS:
        idx = np.linspace(0, n_train - 1, min(n, n_train)).astype(int)
        feats = cols[:k]
        A = Xtr.iloc[idx][feats].to_numpy(float)
        B = Xva[feats].to_numpy(float)
        base = DecisionTreeRegressor(criterion="friedman_mse", max_depth=3,
                                     min_samples_leaf=leaf)
        ngb = NGBRegressor(Dist=Normal, Base=base, n_estimators=MAX_EST,
                           learning_rate=lr, natural_gradient=True,
                           verbose=False, random_state=cfg["seed"])
        t0 = time.time()
        ngb.fit(A, (ytr[idx] - sp_tr[idx]) / s, X_val=B[vi],
                Y_val=(yva[vi] - sp_va[vi]) / s, early_stopping_rounds=30)
        sec = time.time() - t0
        best = getattr(ngb, "best_val_loss_itr", None)
        d = ngb.pred_dist(B, max_iter=None if best is None else best + 1)
        mu = d.params["loc"] * s + sp_va
        sigma = d.params["scale"] * s
        t = evaluate_normal(yva[ok], mu[ok], sigma[ok], regimes=reg[ok])
        g = t.set_index("group")
        rows.append({
            "rows": len(idx), "features": k, "leaf": leaf, "lr": lr,
            "iters": len(ngb.base_models), "best": best, "fit_sec": round(sec, 1),
            "sigma_max": round(float(np.nanmax(sigma)), 1),
            "crps": round(float(g.loc["all", "crps"]), 3),
            "crps_steady": round(float(g.loc["steady", "crps"]), 3),
            "crps_startup": round(float(g.loc["startup", "crps"]), 3),
            "crps_off": round(float(g.loc["off", "crps"]), 3),
            "cov95": round(float(g.loc["all", "cov95"]), 3),
            "width95": round(float(g.loc["all", "width95"]), 1),
        })
        print(rows[-1], flush=True)

    tab = pd.DataFrame(rows)
    tab.to_csv(Path(cfg["outputs"]["dir"]) / "ngb_variants.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n", tab.to_string(index=False))


if __name__ == "__main__":
    main()