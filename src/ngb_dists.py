"""Oct 31: compare NGBoost output distributions on the stable setup.

All variants are scored through the same quantile grid as the LightGBM baseline.
Run: .venv\\Scripts\\python.exe src\\ngb_dists.py
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from ngboost import NGBRegressor, distns
from sklearn.tree import DecisionTreeRegressor

from baselines import SETPOINT_COL, _dirs, load_split
from ingest import load_config
from metrics import DEFAULT_TAUS, evaluate_quantiles
from ngb_timing import ranked_features

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

DISTS = [("Normal", "Normal"), ("Laplace", "Laplace"),
         ("Student-t, df=3", "TFixedDf"), ("Student-t, learned df", "T")]
SIZES = [(20000, 50), (50000, 100)]      # (training rows, features)
LEAF, LR, MAX_EST = 100, 0.04, 400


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
    taus = np.asarray(DEFAULT_TAUS, float)

    rows = []
    for n, k in SIZES:
        idx = np.linspace(0, n_train - 1, min(n, n_train)).astype(int)
        feats = cols[:k]
        A = Xtr.iloc[idx][feats].to_numpy(float)
        B = Xva[feats].to_numpy(float)
        for label, attr in DISTS:
            cls = getattr(distns, attr, None)
            if cls is None:
                print(f"skip {label}: not in this ngboost version")
                continue
            row = {"rows": len(idx), "features": k, "dist": label}
            try:
                base = DecisionTreeRegressor(max_depth=3, min_samples_leaf=LEAF)
                ngb = NGBRegressor(Dist=cls, Base=base, n_estimators=MAX_EST,
                                   learning_rate=LR, natural_gradient=True,
                                   verbose=False, random_state=cfg["seed"])
                t0 = time.time()
                ngb.fit(A, (ytr[idx] - sp_tr[idx]) / s, X_val=B[vi],
                        Y_val=(yva[vi] - sp_va[vi]) / s, early_stopping_rounds=30)
                sec = time.time() - t0
                best = getattr(ngb, "best_val_loss_itr", None)
                d = ngb.pred_dist(B, max_iter=None if best is None else best + 1)
                Qs = np.column_stack([d.dist.ppf(t) for t in taus])
                Q = np.sort(Qs * s + sp_va[:, None], axis=1)
                t = evaluate_quantiles(yva[ok], Q[ok], taus=taus, regimes=reg[ok])
                g = t.set_index("group")
                row.update({"iters": len(ngb.base_models), "fit_sec": round(sec, 1),
                            "crps": round(float(g.loc["all", "crps"]), 3),
                            "steady": round(float(g.loc["steady", "crps"]), 3),
                            "recipe": round(float(g.loc["recipe_change", "crps"]), 3),
                            "startup": round(float(g.loc["startup", "crps"]), 3),
                            "off": round(float(g.loc["off", "crps"]), 3),
                            "cov95": round(float(g.loc["all", "cov95"]), 3),
                            "width95": round(float(g.loc["all", "width95"]), 1),
                            "mae": round(float(g.loc["all", "mae"]), 3)})
            except Exception as e:
                row["error"] = str(e)[:80]
            rows.append(row)
            print(row, flush=True)

    tab = pd.DataFrame(rows)
    tab.to_csv(Path(cfg["outputs"]["dir"]) / "ngb_dists.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n", tab.to_string(index=False))


if __name__ == "__main__":
    main()