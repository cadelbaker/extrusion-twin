"""Paired block-bootstrap: LightGBM quantile CRPS without vs with rolling features.

Usage (from the project root):
    .venv\\Scripts\\python.exe src\\rolling_bootstrap.py
Optional: --a artifacts --b artifacts_roll --dt 10 --block 200 --n 2000 --model LightGBM
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REGIMES = ["steady", "recipe_change", "startup", "off"]


def load(art, dt, key):
    base = Path(art) / f"dt{dt}"
    preds = joblib.load(base / "preds" / "baselines_prob_val.joblib")
    split = joblib.load(base / "splits" / "val.joblib")
    vq = preds["val_q"]
    if isinstance(vq, dict):
        name = [k for k in vq if key.lower() in str(k).lower()]
        if not name:
            raise SystemExit(f"no model containing '{key}' in val_q. Keys: {list(vq)}")
        name = name[0]
        q = np.asarray(vq[name], dtype=float)
    else:
        name = "val_q (array)"
        q = np.asarray(vq, dtype=float)
    taus = np.asarray(preds["taus"], dtype=float)
    y = np.asarray(split["y"], dtype=float).ravel()
    meta = split["meta"]
    return name, q, taus, y, meta


def row_score(y, q, taus):
    """Per-row CRPS approximation: 2 * mean pinball loss over the quantile grid."""
    q = np.sort(q, axis=1)
    d = y[:, None] - q
    pin = np.maximum(taus * d, (taus - 1.0) * d)
    return 2.0 * pin.mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="artifacts")
    ap.add_argument("--b", default="artifacts_roll")
    ap.add_argument("--dt", type=int, default=10)
    ap.add_argument("--block", type=int, default=200)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--model", default="LightGBM")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    na, qa, ta, ya, ma = load(args.a, args.dt, args.model)
    nb, qb, tb, yb, mb = load(args.b, args.dt, args.model)
    print(f"A: {na}  q{qa.shape}  y{ya.shape}")
    print(f"B: {nb}  q{qb.shape}  y{yb.shape}")
    if not np.allclose(ta, tb):
        raise SystemExit("quantile grids differ between A and B")
    n = min(len(qa), len(qb))
    if len(qa) != len(ya) or len(qb) != len(yb) or len(qa) != len(qb):
        print(f"WARNING: length mismatch; trimming everything to the first {n} rows")
    qa, qb, ya, yb = qa[:n], qb[:n], ya[:n], yb[:n]
    if not np.allclose(ya, yb, equal_nan=True):
        raise SystemExit("validation targets differ between A and B: rows not aligned")
    ma = ma.iloc[:n].reset_index(drop=True)

    sa = row_score(ya, qa, ta)
    sb = row_score(ya, qb, ta)
    print(f"sanity (should match your tables, ~2.47 and ~2.40): "
          f"A {sa.mean():.3f}  B {sb.mean():.3f}")

    col = "regime_target" if "regime_target" in ma.columns else None
    groups = {"all": np.ones(n, bool)}
    if col:
        for r in REGIMES:
            groups[r] = (ma[col].astype(str) == r).to_numpy()
    else:
        print("no regime_target column in meta; overall only")

    diff = sa - sb  # positive = rolling features better
    nblk = int(np.ceil(n / args.block))
    blk = np.arange(n) // args.block
    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, nblk, size=(args.n, nblk))
    counts = np.stack([np.bincount(d, minlength=nblk) for d in draws]).astype(float)

    rows = []
    for g, mask in groups.items():
        m = mask.astype(float)
        bs = np.bincount(blk, weights=diff * m, minlength=nblk)
        bn = np.bincount(blk, weights=m, minlength=nblk)
        num, den = counts @ bs, counts @ bn
        ok = den > 0
        boot = num[ok] / den[ok]
        rows.append({
            "group": g, "n": int(mask.sum()),
            "crps_A": sa[mask].mean(), "crps_B": sb[mask].mean(),
            "diff_A_minus_B": diff[mask].mean(),
            "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
        })
    out = pd.DataFrame(rows).set_index("group")
    out["significant"] = (out.ci_lo > 0) | (out.ci_hi < 0)
    pd.set_option("display.width", 200)
    print("\nPaired block bootstrap (positive diff = rolling features better), "
          f"block {args.block}, {args.n} draws:")
    print(out.round(3).to_string())
    Path("outputs").mkdir(exist_ok=True)
    out.to_csv(Path("outputs") / f"rolling_bootstrap_dt{args.dt}.csv")


if __name__ == "__main__":
    main()