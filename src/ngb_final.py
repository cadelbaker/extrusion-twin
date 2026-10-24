"""Final gated Laplace NGBoost: all training rows, several seeds, saved.

Run: .venv\\Scripts\\python.exe src\\ngb_final.py --seeds 5
Reruns skip seeds that already finished (use --force to refit them).
Later code calls predict_quantiles(art, X, regime_now) for new rows.
"""
import argparse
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

N_FEAT, MAX_EST, FRAC = 100, 1000, 0.8


def to_q(m, A, sp, taus):
    d = m["ngb"].pred_dist(A, max_iter=m["iters"])
    Qs = np.column_stack([d.dist.ppf(t) for t in taus])
    return Qs * m["scale"] + sp[:, None]


def predict_quantiles(art, X, rnow):
    """Ensemble quantiles (n, 21) for rows X (processed) with regime_now."""
    mdir = Path(art) / "models" / "ngb_final"
    meta = json.loads((mdir / "meta.json").read_text())
    taus = np.asarray(meta["taus"], float)
    A = X[meta["feats"]].to_numpy(float)
    sp = X[meta["setpoint_col"]].to_numpy(float)
    gS = np.asarray(rnow) == "steady"
    Qs = []
    for k in range(meta["seeds"]):
        Q = np.empty((len(A), len(taus)))
        for g, mask in (("steady", gS), ("not_steady", ~gS)):
            if mask.any():
                m = joblib.load(mdir / f"{g}_seed{k}.joblib")
                Q[mask] = np.sort(to_q(m, A[mask], sp[mask], taus), axis=1)
        Qs.append(Q)
    return np.sort(np.mean(Qs, axis=0), axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    best = json.loads((art / "ngb_best.json").read_text())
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
    mdir = art / "models" / "ngb_final"
    mdir.mkdir(parents=True, exist_ok=True)
    out = Path(cfg["outputs"]["dir"])
    out.mkdir(exist_ok=True)

    def fit_group(g, k):
        p = best[g]
        trm = (rnow_tr == "steady") if g == "steady" else (rnow_tr != "steady")
        vam = gS if g == "steady" else ~gS
        tr_idx = np.where(trm)[0]
        es_idx = np.where(ok & vam)[0][::4]
        r = ytr[tr_idx] - sp_tr[tr_idx]
        s = float(np.std(r))
        s = s if s > 1e-6 else 1.0
        base = DecisionTreeRegressor(max_depth=p["depth"],
                                     min_samples_leaf=p["leaf"])
        ngb = NGBRegressor(Dist=distns.Laplace, Base=base,
                           n_estimators=MAX_EST, learning_rate=p["lr"],
                           natural_gradient=True, verbose=False,
                           minibatch_frac=FRAC, col_sample=FRAC,
                           random_state=cfg["seed"] + k)
        t0 = time.time()
        ngb.fit(A[tr_idx], r / s, X_val=B[es_idx],
                Y_val=(yva[es_idx] - sp_va[es_idx]) / s,
                early_stopping_rounds=30)
        bi = getattr(ngb, "best_val_loss_itr", None)
        m = {"ngb": ngb, "scale": s, "iters": None if bi is None else bi + 1}
        joblib.dump(m, mdir / f"{g}_seed{k}.joblib")
        print(f"seed {k} {g}: {len(ngb.base_models)} iterations on "
              f"{len(tr_idx)} rows, {time.time() - t0:.0f} s", flush=True)
        return m

    def group_crps(Qm, mask):
        m = ok & mask
        return float(np.mean(crps_quantiles(yva[m], Qm[m], taus)))

    def summarize(name, Qm):
        t = evaluate_quantiles(yva[ok], Qm[ok], taus=taus,
                               regimes=reg[ok]).set_index("group")
        return {"model": name,
                "crps": round(float(t.loc["all", "crps"]), 3),
                "steady_at_t": round(group_crps(Qm, gS), 3),
                "other_at_t": round(group_crps(Qm, ~gS), 3),
                "cov95": round(float(t.loc["all", "cov95"]), 3),
                "width95": round(float(t.loc["all", "width95"]), 1),
                "mae": round(float(t.loc["all", "mae"]), 3)}

    seeds_q, rows = [], []
    for k in range(args.seeds):
        qf = mdir / f"seed{k}_val_q.joblib"
        if qf.exists() and not args.force:
            Q = joblib.load(qf)
            print(f"seed {k}: loaded saved result", flush=True)
        else:
            ms, mn = fit_group("steady", k), fit_group("not_steady", k)
            Qs = np.sort(to_q(ms, B, sp_va, taus), axis=1)
            Qn = np.sort(to_q(mn, B, sp_va, taus), axis=1)
            Q = np.where(gS[:, None], Qs, Qn)
            joblib.dump(Q, qf)
        seeds_q.append(Q)
        rows.append(summarize(f"seed {k}", Q))
        print(rows[-1], flush=True)

    ens = np.sort(np.mean(seeds_q, axis=0), axis=1)
    rows.append(summarize(f"ensemble of {args.seeds} seeds", ens))
    ql = joblib.load(art / "preds" / "baselines_prob_val.joblib")["val_q"]
    rows.append(summarize("LightGBM quantile (reference)", ql))
    tab = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n", tab.to_string(index=False))
    sd = tab.iloc[:args.seeds][["crps", "cov95", "width95"]].std()
    print("\nstd across seeds:", sd.round(4).to_dict())
    cov = float(tab.iloc[args.seeds]["cov95"])
    verdict = "meets" if abs(cov - 0.95) <= 0.02 else "FAILS"
    print(f"ensemble 95% coverage {cov:.3f} {verdict} the within-0.02 rule")

    tab.to_csv(out / "ngb_final.csv", index=False)
    joblib.dump({"val_q": ens, "val_q_seeds": np.stack(seeds_q),
                 "taus": taus}, art / "preds" / "ngb_final_val.joblib")
    meta = {"feats": feats, "setpoint_col": SETPOINT_COL,
            "seeds": args.seeds, "taus": [float(t) for t in taus],
            "params": best, "gate": "regime_now == steady",
            "minibatch_frac": FRAC, "col_sample": FRAC,
            "max_estimators": MAX_EST,
            "preprocess": str(art / "preprocess.joblib")}
    (mdir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved models and meta.json in {mdir}")


if __name__ == "__main__":
    main()