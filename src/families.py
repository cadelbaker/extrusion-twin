"""Nov 4: running-regime table and output-family comparison (validation).

Run: .venv\\Scripts\\python.exe src\\families.py
Options: --part running | families | both (default both)
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from ngboost import NGBRegressor, distns  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

from baselines import SETPOINT_COL, _dirs, load_split  # noqa: E402
from ingest import load_config  # noqa: E402
from metrics import DEFAULT_TAUS, crps_quantiles  # noqa: E402
from ngb_timing import ranked_features  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

FAMS = [("Normal", "Normal"), ("Laplace", "Laplace"),
        ("Student-t df=3", "TFixedDf")]
N_ROWS, N_FEAT, MAX_EST = 20000, 50, 1000


def pick(mask, n):
    ids = np.where(mask)[0]
    return ids[np.linspace(0, len(ids) - 1, min(n, len(ids))).astype(int)]


def interval_stats(y, Q):
    mid = Q.shape[1] // 2
    return {"cov95": float(np.mean((y >= Q[:, 0]) & (y <= Q[:, -1]))),
            "width95": float(np.mean(Q[:, -1] - Q[:, 0])),
            "mae": float(np.mean(np.abs(y - Q[:, mid])))}


def running_table(cfg, art, tr, va, taus, out):
    y = va["y"].to_numpy(float)
    ynow = va["meta"]["y_now"].to_numpy(float)
    rnow = va["meta"]["regime_now"].to_numpy()
    ok = ~np.isnan(ynow)
    ytr = tr["y"].to_numpy(float)
    ynow_tr = tr["meta"]["y_now"].to_numpy(float)
    rnow_tr = tr["meta"]["regime_now"].to_numpy()
    okt = ~np.isnan(ynow_tr)
    res = ytr - ynow_tr
    glob = np.quantile(res[okt], taus)
    P = np.full((len(y), len(taus)), np.nan)
    for g in np.unique(rnow):
        m = okt & (rnow_tr == g)
        qg = np.quantile(res[m], taus) if m.sum() >= 50 else glob
        P[rnow == g] = ynow[rnow == g][:, None] + qg
    preds = {
        "gated Laplace NGBoost (5-seed ensemble)":
            joblib.load(art / "preds" / "ngb_final_val.joblib")["val_q"],
        "LightGBM quantile":
            joblib.load(art / "preds" / "baselines_prob_val.joblib")["val_q"],
        "persistence + empirical quantiles by regime": P,
    }
    masks = {"all rows": ok, "running (target > 0)": ok & (y > 0),
             "off (target = 0)": ok & (y <= 0)}
    rows = []
    for name, Q in preds.items():
        Q = np.sort(np.asarray(Q, float), axis=1)
        for mk, m in masks.items():
            st = interval_stats(y[m], Q[m])
            rows.append({"model": name, "rows": mk, "n": int(m.sum()),
                         "crps": round(float(np.mean(
                             crps_quantiles(y[m], Q[m], taus))), 3),
                         "cov95": round(st["cov95"], 3),
                         "width95": round(st["width95"], 1),
                         "mae": round(st["mae"], 3)})
    tab = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\nRunning-regime table (validation):")
    print(tab.to_string(index=False))
    tab.to_csv(out / "running_regime_val.csv", index=False)


def families(cfg, art, tr, va, taus, out):
    best = json.loads((art / "ngb_best.json").read_text())
    Xtr, Xva = tr["X"], va["X"]
    ytr, yva = tr["y"].to_numpy(float), va["y"].to_numpy(float)
    sp_tr = Xtr[SETPOINT_COL].to_numpy(float)
    sp_va = Xva[SETPOINT_COL].to_numpy(float)
    rnow_tr = tr["meta"]["regime_now"].to_numpy()
    rnow_va = va["meta"]["regime_now"].to_numpy()
    ok = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
    feats = ranked_features(art, list(Xtr.columns))[:N_FEAT]
    A = Xtr[feats].to_numpy(float)
    B = Xva[feats].to_numpy(float)
    rows, pits = [], {}
    for g in ("steady", "not_steady"):
        p = best[g]
        is_s = g == "steady"
        trm = (rnow_tr == "steady") if is_s else (rnow_tr != "steady")
        vam = (rnow_va == "steady") if is_s else (rnow_va != "steady")
        tr_idx = pick(trm, N_ROWS)
        sc_idx = np.where(ok & vam)[0]
        es_idx = sc_idx[::4]
        r = ytr[tr_idx] - sp_tr[tr_idx]
        s = float(np.std(r))
        s = s if s > 1e-6 else 1.0
        ys = (yva[sc_idx] - sp_va[sc_idx]) / s
        for label, attr in FAMS:
            base = DecisionTreeRegressor(max_depth=p["depth"],
                                         min_samples_leaf=p["leaf"])
            ngb = NGBRegressor(Dist=getattr(distns, attr), Base=base,
                               n_estimators=MAX_EST,
                               learning_rate=p["lr"],
                               natural_gradient=True, verbose=False,
                               random_state=cfg["seed"])
            t0 = time.time()
            ngb.fit(A[tr_idx], r / s, X_val=B[es_idx],
                    Y_val=(yva[es_idx] - sp_va[es_idx]) / s,
                    early_stopping_rounds=30)
            bi = getattr(ngb, "best_val_loss_itr", None)
            d = ngb.pred_dist(B[sc_idx],
                              max_iter=None if bi is None else bi + 1)
            ll = d.dist.logpdf(ys) - np.log(s)
            fin = np.isfinite(ll)
            pit = np.sort(np.clip(d.dist.cdf(ys), 0.0, 1.0))
            ks = float(np.max(np.abs(pit - (np.arange(len(pit)) + 0.5)
                                     / len(pit))))
            Qs = np.column_stack([d.dist.ppf(t) for t in taus])
            Q = np.sort(Qs * s + sp_va[sc_idx][:, None], axis=1)
            yy = yva[sc_idx]
            st = interval_stats(yy, Q)
            rows.append({"group": g, "family": label,
                         "iters": len(ngb.base_models),
                         "nll": round(float(-np.mean(ll[fin])), 3),
                         "nonfinite": int((~fin).sum()),
                         "crps": round(float(np.mean(
                             crps_quantiles(yy, Q, taus))), 4),
                         "cov95": round(st["cov95"], 3),
                         "width95": round(st["width95"], 2),
                         "pit_ks": round(ks, 3)})
            pits[(g, label)] = pit
            print(rows[-1], f"{time.time() - t0:.0f} s", flush=True)
    tab = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\nOutput families (validation, 20,000 x 50, tuned settings):")
    print(tab.to_string(index=False))
    tab.to_csv(out / "families_val.csv", index=False)

    figs = out / "figs"
    figs.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for i, g in enumerate(("steady", "not_steady")):
        for j, (label, _) in enumerate(FAMS):
            ax = axes[i, j]
            ax.hist(pits[(g, label)], bins=10, range=(0, 1), density=True,
                    color="#1f77b4")
            ax.axhline(1.0, color="k", lw=1)
            ax.set_title(f"{g}: {label}", fontsize=10)
            ax.set_xlabel("PIT")
    fig.tight_layout()
    fig.savefig(figs / "pit_families_val.png", dpi=160)
    plt.close(fig)
    print(f"saved {figs / 'pit_families_val.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["running", "families", "both"],
                    default="both")
    args = ap.parse_args()
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    tr, va = load_split(cfg, "train"), load_split(cfg, "val")
    taus = np.asarray(DEFAULT_TAUS, float)
    out = Path(cfg["outputs"]["dir"])
    out.mkdir(exist_ok=True)
    if args.part in ("running", "both"):
        running_table(cfg, art, tr, va, taus, out)
    if args.part in ("families", "both"):
        families(cfg, art, tr, va, taus, out)


if __name__ == "__main__":
    main()