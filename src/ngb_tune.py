"""Nov 3: tune one gated Laplace NGBoost model on a 20,000 x 50 subsample.

Run: .venv\\Scripts\\python.exe src\\ngb_tune.py --group steady --n 6
     .venv\\Scripts\\python.exe src\\ngb_tune.py --group not_steady --n 4
"""
import argparse
import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from ngboost import NGBRegressor, distns
from sklearn.tree import DecisionTreeRegressor

from baselines import SETPOINT_COL, _dirs, load_split
from ingest import load_config
from metrics import DEFAULT_TAUS, crps_quantiles
from ngb_timing import ranked_features

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

N_ROWS, N_FEAT, MAX_EST = 20000, 50, 1000
GRID = {"lr": [0.02, 0.04, 0.08], "leaf": [50, 100, 200], "depth": [3, 4]}
START = (0.04, 100, 3)  # settings used so far; always run first
COV_TOL = 0.03  # group-level 95% coverage must be within this of 0.95


def pick(mask, n):
    ids = np.where(mask)[0]
    return ids[np.linspace(0, len(ids) - 1, min(n, len(ids))).astype(int)]


def make_configs(n, seed):
    allc = list(itertools.product(GRID["lr"], GRID["leaf"], GRID["depth"]))
    allc = [c for c in allc if c != START]
    rng = np.random.default_rng(seed)
    rng.shuffle(allc)
    return [START] + allc[: max(n - 1, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["steady", "not_steady"], required=True)
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()

    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    tr, va = load_split(cfg, "train"), load_split(cfg, "val")
    Xtr, Xva = tr["X"], va["X"]
    ytr, yva = tr["y"].to_numpy(float), va["y"].to_numpy(float)
    sp_tr = Xtr[SETPOINT_COL].to_numpy(float)
    sp_va = Xva[SETPOINT_COL].to_numpy(float)
    rnow_tr = tr["meta"]["regime_now"].to_numpy()
    rnow_va = va["meta"]["regime_now"].to_numpy()
    ok = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
    taus = np.asarray(DEFAULT_TAUS, float)
    feats = ranked_features(art, list(Xtr.columns))[:N_FEAT]
    A = Xtr[feats].to_numpy(float)
    B = Xva[feats].to_numpy(float)

    steady = args.group == "steady"
    tr_mask = (rnow_tr == "steady") if steady else (rnow_tr != "steady")
    va_mask = (rnow_va == "steady") if steady else (rnow_va != "steady")
    tr_idx = pick(tr_mask, N_ROWS)
    sc_idx = np.where(ok & va_mask)[0]
    es_idx = sc_idx[::4]
    print(f"group {args.group}: train rows used {len(tr_idx)}, "
          f"validation rows scored {len(sc_idx)}", flush=True)

    r = ytr[tr_idx] - sp_tr[tr_idx]
    s = float(np.std(r))
    s = s if s > 1e-6 else 1.0
    y = yva[sc_idx]

    mid = len(taus) // 2

    def fit_one(lr, leaf, depth):
        base = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf)
        ngb = NGBRegressor(Dist=distns.Laplace, Base=base,
                           n_estimators=MAX_EST, learning_rate=lr,
                           natural_gradient=True, verbose=False,
                           random_state=cfg["seed"])
        t0 = time.time()
        ngb.fit(A[tr_idx], r / s, X_val=B[es_idx],
                Y_val=(yva[es_idx] - sp_va[es_idx]) / s,
                early_stopping_rounds=30)
        sec = time.time() - t0
        best = getattr(ngb, "best_val_loss_itr", None)
        mi = None if best is None else best + 1
        d = ngb.pred_dist(B[sc_idx], max_iter=mi)
        Qs = np.column_stack([d.dist.ppf(t) for t in taus])
        Q = np.sort(Qs * s + sp_va[sc_idx][:, None], axis=1)
        lo, hi = Q[:, 0], Q[:, -1]
        return {"lr": lr, "leaf": leaf, "depth": depth,
                "iters": len(ngb.base_models), "sec": round(sec),
                "crps": round(float(np.mean(crps_quantiles(y, Q, taus))), 4),
                "cov95": round(float(np.mean((y >= lo) & (y <= hi))), 3),
                "width95": round(float(np.mean(hi - lo)), 2),
                "mae": round(float(np.mean(np.abs(y - Q[:, mid]))), 3)}

    out_dir = Path(cfg["outputs"]["dir"])
    out_dir.mkdir(exist_ok=True)
    rows = []
    for lr, leaf, depth in make_configs(args.n, cfg["seed"]):
        rows.append(fit_one(lr, leaf, depth))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out_dir / f"ngb_tune_{args.group}.csv",
                                  index=False)

    tab = pd.DataFrame(rows)
    good = tab[(tab.cov95 - 0.95).abs() <= COV_TOL]
    note = ""
    if good.empty:
        good, note = tab, " (no setting met the coverage rule)"
    best = good.sort_values("crps").iloc[0]
    pd.set_option("display.width", 200)
    print("\n", tab.sort_values("crps").to_string(index=False))
    print(f"\nbest for {args.group}: lr {best.lr}, leaf {int(best.leaf)}, "
          f"depth {int(best.depth)}, CRPS {best.crps}, "
          f"cov95 {best.cov95}{note}")

    jf = art / "ngb_best.json"
    saved = json.loads(jf.read_text()) if jf.exists() else {}
    saved[args.group] = {"lr": float(best.lr), "leaf": int(best.leaf),
                         "depth": int(best.depth), "iters": int(best.iters),
                         "crps": float(best.crps), "cov95": float(best.cov95)}
    jf.write_text(json.dumps(saved, indent=2))
    print(f"saved {jf}")


if __name__ == "__main__":
    main()