"""Oct 31: regime-gated NGBoost (steady at t vs not steady at t), best distribution per group.

Run: .venv\\Scripts\\python.exe src\\ngb_gated.py
"""
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from ngboost import NGBRegressor, distns
from sklearn.tree import DecisionTreeRegressor

from baselines import SETPOINT_COL, _dirs, load_split
from ingest import load_config
from metrics import DEFAULT_TAUS, crps_quantiles, evaluate_quantiles
from ngb_timing import ranked_features

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

N_ROWS, N_FEAT, LEAF, LR, MAX_EST = 20000, 50, 100, 0.04, 600
S_DISTS = [("Laplace", "Laplace"), ("Student-t df=3", "TFixedDf")]
N_DISTS = [("Normal", "Normal"), ("Laplace", "Laplace")]


def pick(mask, n):
    ids = np.where(mask)[0]
    return ids[np.linspace(0, len(ids) - 1, min(n, len(ids))).astype(int)]


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    tr, va = load_split(cfg, "train"), load_split(cfg, "val")
    Xtr, Xva = tr["X"], va["X"]
    ytr, yva = tr["y"].to_numpy(float), va["y"].to_numpy(float)
    sp_tr = Xtr[SETPOINT_COL].to_numpy(float)
    sp_va = Xva[SETPOINT_COL].to_numpy(float)
    reg = va["meta"]["regime_target"].to_numpy()
    rnow_tr = tr["meta"]["regime_now"].to_numpy()
    rnow_va = va["meta"]["regime_now"].to_numpy()
    ok = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
    taus = np.asarray(DEFAULT_TAUS, float)
    feats = ranked_features(art, list(Xtr.columns))[:N_FEAT]
    A = Xtr[feats].to_numpy(float)
    B = Xva[feats].to_numpy(float)
    gS = rnow_va == "steady"
    print(f"steady at t: train {int((rnow_tr == 'steady').sum())}, "
          f"val {int(gS.sum())}; not steady: train {int((rnow_tr != 'steady').sum())}, val {int((~gS).sum())}")

    tr_S, tr_N = pick(rnow_tr == "steady", N_ROWS), pick(rnow_tr != "steady", N_ROWS)
    es_S = np.where(ok & gS)[0][::4]
    es_N = np.where(ok & ~gS)[0][::4]

    def fit_q(attr, tr_idx, es_idx):
        r = ytr[tr_idx] - sp_tr[tr_idx]
        s = float(np.std(r))
        s = s if s > 1e-6 else 1.0
        base = DecisionTreeRegressor(max_depth=3, min_samples_leaf=LEAF)
        ngb = NGBRegressor(Dist=getattr(distns, attr), Base=base, n_estimators=MAX_EST,
                           learning_rate=LR, natural_gradient=True, verbose=False,
                           random_state=cfg["seed"])
        t0 = time.time()
        ngb.fit(A[tr_idx], r / s, X_val=B[es_idx],
                Y_val=(yva[es_idx] - sp_va[es_idx]) / s, early_stopping_rounds=30)
        sec = time.time() - t0
        best = getattr(ngb, "best_val_loss_itr", None)
        d = ngb.pred_dist(B, max_iter=None if best is None else best + 1)
        Qs = np.column_stack([d.dist.ppf(t) for t in taus])
        Q = np.sort(Qs * s + sp_va[:, None], axis=1)
        return Q, len(ngb.base_models), sec

    QS, QN = {}, {}
    for label, attr in S_DISTS:
        QS[label] = fit_q(attr, tr_S, es_S)
        print(f"steady model {label}: {QS[label][1]} iterations, {QS[label][2]:.0f} s", flush=True)
    for label, attr in N_DISTS:
        QN[label] = fit_q(attr, tr_N, es_N)
        print(f"not-steady model {label}: {QN[label][1]} iterations, {QN[label][2]:.0f} s", flush=True)

    def group_crps(Q, mask):
        m = ok & mask
        return float(np.mean(crps_quantiles(yva[m], Q[m], taus)))

    rows = []
    for ls, (qs, _, _) in QS.items():
        for ln, (qn, _, _) in QN.items():
            Q = np.where(gS[:, None], qs, qn)
            t = evaluate_quantiles(yva[ok], Q[ok], taus=taus, regimes=reg[ok]).set_index("group")
            rows.append({"steady_at_t": ls, "not_steady_at_t": ln,
                         "crps": round(float(t.loc["all", "crps"]), 3),
                         "crps_steady_rows": round(group_crps(Q, gS), 3),
                         "crps_other_rows": round(group_crps(Q, ~gS), 3),
                         "steady": round(float(t.loc["steady", "crps"]), 3),
                         "recipe": round(float(t.loc["recipe_change", "crps"]), 3),
                         "startup": round(float(t.loc["startup", "crps"]), 3),
                         "off": round(float(t.loc["off", "crps"]), 3),
                         "cov95": round(float(t.loc["all", "cov95"]), 3),
                         "width95": round(float(t.loc["all", "width95"]), 1),
                         "mae": round(float(t.loc["all", "mae"]), 3)})
    pr = joblib.load(art / "preds" / "baselines_prob_val.joblib")
    ql = pr["val_q"]
    ref = {"LightGBM quantile (reference), steady-at-t rows": group_crps(ql, gS),
           "LightGBM quantile (reference), other rows": group_crps(ql, ~gS)}
    tab = pd.DataFrame(rows)
    tab.to_csv(Path(cfg["outputs"]["dir"]) / "ngb_gated.csv", index=False)
    pd.set_option("display.width", 230)
    print("\n", tab.to_string(index=False))
    for k, v in ref.items():
        print(f"{k}: CRPS {v:.3f}")


if __name__ == "__main__":
    main()