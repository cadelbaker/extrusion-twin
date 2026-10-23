"""Oct 31: time NGBoost on subsamples and extrapolate to the full training set.

Run: .venv\\Scripts\\python.exe src\\ngb_timing.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from ngboost import NGBRegressor
from ngboost.distns import Normal

from baselines import SETPOINT_COL, _dirs, load_split
from ingest import load_config
from metrics import evaluate_normal

CONFIGS = [(5000, 50), (20000, 50), (20000, 344), (50000, 100)]   # (training rows, features)
N_EST = 100


def ranked_features(art, columns):
    m = xgb.XGBRegressor()
    m.load_model(str(art / "models" / "xgb_a_setpoint.json"))
    score = m.get_booster().get_score(importance_type="gain")
    ranked = [c for c in sorted(score, key=score.get, reverse=True) if c in set(columns)]
    return ranked + [c for c in columns if c not in set(ranked)]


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
    print(f"full training set: {n_train} rows, {n_feat} features")

    rows = []
    for n, k in CONFIGS:
        n = min(n, n_train)
        k = min(k, n_feat)
        idx = np.linspace(0, n_train - 1, n).astype(int)        # evenly spaced in time
        feats = cols[:k]
        A = Xtr.iloc[idx][feats].to_numpy(float)
        B = Xva[feats].to_numpy(float)
        ngb = NGBRegressor(Dist=Normal, n_estimators=N_EST, learning_rate=0.04,
                           natural_gradient=True, verbose=False, random_state=cfg["seed"])
        t0 = time.time()
        ngb.fit(A, ytr[idx] - sp_tr[idx])
        sec = time.time() - t0
        d = ngb.pred_dist(B)
        mu, sigma = d.params["loc"] + sp_va, d.params["scale"]
        t = evaluate_normal(yva[ok], mu[ok], sigma[ok], regimes=reg[ok])
        allrow = t[t["group"] == "all"].iloc[0]
        per_iter = sec / N_EST
        est_min = per_iter * (n_train / n) * (n_feat / k) * 500 / 60     # rough: linear in rows and features
        rows.append({"rows": n, "features": k, "fit_sec": round(sec, 1), "sec_per_iter": round(per_iter, 3),
                     "val_crps": round(float(allrow["crps"]), 3), "val_rmse": round(float(allrow["rmse"]), 3),
                     "est_full_fit_min_500_iter": round(est_min, 1)})
        print(rows[-1], flush=True)

    tab = pd.DataFrame(rows)
    Path(cfg["outputs"]["dir"]).mkdir(exist_ok=True)
    tab.to_csv(Path(cfg["outputs"]["dir"]) / "ngb_timing.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n", tab.to_string(index=False))


if __name__ == "__main__":
    main()