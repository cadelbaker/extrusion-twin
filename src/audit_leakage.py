"""Leakage audit on the real data and the saved splits.
Run: .venv\Scripts\python.exe src\audit_leakage.py
"""
import numpy as np
import pandas as pd

from baselines import load_split
from ingest import load_config, load_data
from preprocess import embargo_minutes, make_supervised
from rolling import add_rolling
from segments import add_segments

FAILS = []


def check(ok, msg, detail=""):
    print(("ok   " if ok else "FAIL ") + msg + (f"   [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(msg)


def main():
    cfg = load_config("config.yaml")
    tc, ycol = cfg["data"]["time_col"], cfg["data"]["target"]
    dt_min = cfg["horizon"]["delta_t_minutes"]
    tol_min = cfg["horizon"]["target_tolerance_minutes"]
    df = add_segments(load_data(cfg), cfg)
    print(f"raw rows {len(df)}, time sorted: {df[tc].is_monotonic_increasing}, "
          f"unique times: {df[tc].is_unique}")
    check(df[tc].is_monotonic_increasing and df[tc].is_unique, "raw data sorted by unique time")

    # A. Prefix invariance: features at t must not change when later rows are removed
    print("\nA. Prefix invariance (rebuilding on 40,000 and 60,000 rows)")
    n1, n2 = 40000, 60000
    s1, f1 = make_supervised(df.iloc[:n1], cfg)
    s2, f2 = make_supervised(df.iloc[:n2], cfg)
    cut = df[tc].iloc[n1 - 1] - pd.Timedelta(minutes=20)
    a1 = s1[s1[tc] <= cut].set_index(tc)
    a2 = s2[s2[tc] <= cut].set_index(tc)
    check(a1.index.equals(a2.index), "same rows kept in both prefixes",
          f"{len(a1)} vs {len(a2)}")
    idx = a1.index.intersection(a2.index)
    cols = [c for c in f1 if c in f2]
    same_feats = np.array_equal(a1.loc[idx, cols].to_numpy(), a2.loc[idx, cols].to_numpy(),
                                equal_nan=True)
    check(same_feats, f"all {len(cols)} features identical", f"{len(idx)} rows compared")
    check((a1.loc[idx, "regime_now"] == a2.loc[idx, "regime_now"]).all(), "regime_now identical")
    check(np.array_equal(a1.loc[idx, "y_now"].to_numpy(), a2.loc[idx, "y_now"].to_numpy(),
                         equal_nan=True), "y_now identical")

    # B. Rolling features are trailing only (tested directly on five real columns)
    print("\nB. Rolling windows")
    rc = [c for c in f1 if df[c].nunique() > 1][:5]
    wins = cfg["features"].get("rolling_minutes") or [10, 30]
    r1 = add_rolling(df.iloc[:n1][[tc, "segment"] + rc].astype({c: "float64" for c in rc}),
                     rc, wins, tc)
    r2 = add_rolling(df.iloc[:n2][[tc, "segment"] + rc].astype({c: "float64" for c in rc}),
                     rc, wins, tc).iloc[:n1]
    check(np.allclose(r1.to_numpy(), r2.to_numpy(), equal_nan=True, rtol=1e-6, atol=1e-6),
          "rolling features unchanged by later rows", f"{r1.shape[1]} columns")

    # C. Saved splits: order, embargo, target alignment
    print("\nC. Saved splits")
    parts = {k: load_split(cfg, k) for k in ("train", "val", "test")}
    meta = {k: p["meta"].reset_index(drop=True) for k, p in parts.items()}
    for k in parts:
        check(meta[k][tc].is_monotonic_increasing, f"{k} sorted by time", f"{len(meta[k])} rows")
    tgt_end = {k: (meta[k][tc] + pd.to_timedelta(np.round(meta[k]["lag_minutes"] * 60), unit="s")).max()
               for k in parts}
    emb = embargo_minutes(cfg)
    for a, b in (("train", "val"), ("val", "test")):
        gap = (meta[b][tc].min() - meta[a][tc].max()).total_seconds() / 60
        check(gap >= emb, f"gap {a} to {b} at least the embargo ({emb} min)", f"{gap:.0f} min")
        check(tgt_end[a] < meta[b][tc].min(), f"every {a} target is earlier than the first {b} row",
              f"last {a} target {tgt_end[a]}, first {b} row {meta[b][tc].min()}")
        shared = set(meta[a]["segment"]) & set(meta[b]["segment"])
        print(f"     info: {len(shared)} segment(s) span the {a}/{b} boundary (allowed, rows are separated in time)")
    lag = pd.concat([m["lag_minutes"] for m in meta.values()])
    check(lag.min() >= dt_min - 1e-6 and lag.max() <= dt_min + tol_min + 1e-6,
          f"target lag within [{dt_min}, {dt_min + tol_min}] minutes",
          f"min {lag.min():.1f}, max {lag.max():.1f}")

    raw = df.set_index(tc)[ycol]
    rng = np.random.default_rng(0)
    for k in parts:
        i = rng.choice(len(meta[k]), size=min(2000, len(meta[k])), replace=False)
        tt = meta[k][tc].iloc[i] + pd.to_timedelta(np.round(meta[k]["lag_minutes"].iloc[i] * 60), unit="s")
        want = raw.reindex(tt.to_numpy()).to_numpy()
        got = parts[k]["y"].iloc[i].to_numpy(float)
        check(np.array_equal(want, got, equal_nan=True), f"{k}: stored target equals raw thickness at t+lag",
              "2000 random rows")

    # D. Regime thresholds and delta t were set from the first 80% of raw rows
    print("\nD. Rows used to set the regime thresholds and delta t")
    n_train = int(len(df) * cfg["split"]["train"])
    t_raw = df[tc].iloc[n_train - 1]
    t_val0 = meta["val"][tc].min()
    check(t_raw < t_val0, "raw 80% mark is before the first validation row",
          f"raw 80% mark {t_raw}, last train row {meta['train'][tc].max()}, first val row {t_val0}")

    # E. Feature columns
    print("\nE. Feature columns")
    X = parts["val"]["X"]
    banned = {ycol, "y_now", "y_target", "regime_now", "regime_target", "regime", "segment", tc}
    check(not (banned & set(X.columns)), "no target, label, segment or time column among the features",
          f"{X.shape[1]} features")
    sib = [c for c in X.columns if "dicke" in c.lower()]
    print("     thickness-related feature names for your review:", sib)
    y = parts["val"]["y"].to_numpy(float)
    cor = X.corrwith(pd.Series(y)).abs().sort_values(ascending=False)
    print("     top 10 |correlation| with the validation target:\n" + cor.head(10).round(3).to_string())
    check(cor.max() < 0.99, "no feature is almost identical to the target", f"max {cor.max():.3f}")

    print("\nALL CHECKS PASSED" if not FAILS else f"\n{len(FAILS)} CHECK(S) FAILED: {FAILS}")


if __name__ == "__main__":
    main()