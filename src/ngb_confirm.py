"""Nov 3: confirm the tuned gated Laplace models on 50,000 x 100.

Run: .venv\\Scripts\\python.exe src\\ngb_confirm.py
"""
import json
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

N_ROWS, N_FEAT, MAX_EST = 50000, 100, 1000


def pick(mask, n):
    ids = np.where(mask)[0]
    return ids[np.linspace(0, len(ids) - 1, min(n, len(ids))).astype(int)]


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    best = json.loads((art / "ngb_best.json").read_text())
    print("settings:", best, flush=True)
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

    def fit_q(group, tr_idx, es_idx):
        p = best[group]
        r = ytr[tr_idx] - sp_tr[tr_idx]
        s = float(np.std(r))
        s = s if s > 1e-6 else 1.0
        base = DecisionTreeRegressor(max_depth=p["depth"],
                                     min_samples_leaf=p["leaf"])
        ngb = NGBRegressor(Dist=distns.Laplace, Base=base,
                           n_estimators=MAX_EST, learning_rate=p["lr"],
                           natural_gradient=True, verbose=False,
                           random_state=cfg["seed"])
        t0 = time.time()
        ngb.fit(A[tr_idx], r / s, X_val=B[es_idx],
                Y_val=(yva[es_idx] - sp_va[es_idx]) / s,
                early_stopping_rounds=30)
        sec = time.time() - t0
        bi = getattr(ngb, "best_val_loss_itr", None)
        d = ngb.pred_dist(B, max_iter=None if bi is None else bi + 1)
        Qs = np.column_stack([d.dist.ppf(t) for t in taus])
        Q = np.sort(Qs * s + sp_va[:, None], axis=1)
        print(f"{group}: {len(ngb.base_models)} iterations, {sec:.0f} s",
              flush=True)
        return Q

    tr_S = pick(rnow_tr == "steady", N_ROWS)
    tr_N = pick(rnow_tr != "steady", N_ROWS)
    es_S = np.where(ok & gS)[0][::4]
    es_N = np.where(ok & ~gS)[0][::4]
    QS = fit_q("steady", tr_S, es_S)
    QN = fit_q("not_steady", tr_N, es_N)
    Q = np.where(gS[:, None], QS, QN)

    def group_crps(Qm, mask):
        m = ok & mask
        return float(np.mean(crps_quantiles(yva[m], Qm[m], taus)))

    pr = joblib.load(art / "preds" / "baselines_prob_val.joblib")
    ql = pr["val_q"]
    rows = []
    for name, Qm in [("gated Laplace (tuned, 50k x 100)", Q),
                     ("LightGBM quantile (reference)", ql)]:
        t = evaluate_quantiles(yva[ok], Qm[ok], taus=taus,
                               regimes=reg[ok]).set_index("group")
        rows.append({"model": name,
                     "crps": round(float(t.loc["all", "crps"]), 3),
                     "steady_at_t": round(group_crps(Qm, gS), 3),
                     "other_at_t": round(group_crps(Qm, ~gS), 3),
                     "steady": round(float(t.loc["steady", "crps"]), 3),
                     "recipe": round(float(t.loc["recipe_change", "crps"]), 3),
                     "startup": round(float(t.loc["startup", "crps"]), 3),
                     "off": round(float(t.loc["off", "crps"]), 3),
                     "cov95": round(float(t.loc["all", "cov95"]), 3),
                     "width95": round(float(t.loc["all", "width95"]), 1),
                     "mae": round(float(t.loc["all", "mae"]), 3)})
    tab = pd.DataFrame(rows)
    pd.set_option("display.width", 230)
    print("\n", tab.to_string(index=False))
    cov = float(tab.loc[0, "cov95"])
    verdict = "meets" if abs(cov - 0.95) <= 0.02 else "FAILS"
    print(f"\noverall 95% coverage {cov:.3f} {verdict} the within-0.02 rule")
    tab.to_csv(Path(cfg["outputs"]["dir"]) / "ngb_confirm.csv", index=False)
    joblib.dump({"val_q": Q, "taus": taus, "params": best},
                art / "preds" / "ngb_confirm_val.joblib")


if __name__ == "__main__":
    main()