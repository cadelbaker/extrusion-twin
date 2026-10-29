"""Recompute the regime settle-time percentiles with the original training portion
(first 80% of raw rows) and with a strict cut at the last training row of the split.
Run: .venv\Scripts\python.exe src\audit_thresholds.py
"""
import numpy as np
import pandas as pd

from baselines import load_split
from ingest import load_config, load_data
from segments import add_segments, train_rows

cfg = load_config("config.yaml")
df = add_segments(load_data(cfg), cfg)
tc, y = cfg["data"]["time_col"], cfg["data"]["target"]
step = cfg["data"]["sampling_minutes"]
rg = cfg["regimes"]
off = rg["off_threshold"]

g = df.groupby("segment")
prev_y = g[y].shift(1)
startup_ev = (prev_y <= off) & (df[y] > off)
recipe_ev = pd.Series(False, index=df.index)
for col in rg["recipe_cols"]:
    d = g[col].diff().abs()
    recipe_ev |= (d > rg["recipe_tol"]) & (prev_y > off) & (df[y] > off)

lo, hi = [int(m / step) for m in rg["plateau_window_minutes"]]
hold = int(rg["hold_minutes"] / step)


def settle_minutes(part, event_mask):
    res, skipped = [], 0
    for _, seg in part.groupby("segment"):
        ys = seg[y].to_numpy()
        for p in np.flatnonzero(event_mask.loc[seg.index].to_numpy()):
            w = ys[p + lo: p + hi + 1]
            if len(w) < hi - lo + 1 or np.isnan(w).any() or (w <= off).any():
                skipped += 1
                continue
            plateau = np.median(w)
            within = np.abs(ys[p: p + hi + 1] - plateau) <= rg["settle_tol"] * plateau
            ok = np.convolve(within.astype(int), np.ones(hold, dtype=int), mode="valid") == hold
            if ok.any():
                res.append(int(np.argmax(ok)) * step)
            else:
                skipped += 1
    return np.array(res), skipped


last_train = load_split(cfg, "train")["meta"][tc].max()
old = df[train_rows(df, cfg) & df["segment_ok"]]
new = old[old[tc] <= last_train]
print(f"original portion: {len(old)} rows up to {old[tc].max()}")
print(f"strict portion:   {len(new)} rows up to {new[tc].max()} (last training row)")
print(f"configured thresholds: startup {rg['startup_minutes']} min, recipe change {rg['recipe_change_minutes']} min\n")
for name, ev in (("startup", startup_ev), ("recipe change", recipe_ev)):
    for label, part in (("original", old), ("strict  ", new)):
        s, sk = settle_minutes(part, ev)
        pc = np.percentile(s, [50, 75, 90, 95]).round(1)
        print(f"{name:14s} {label}: {len(s)} events used, {sk} skipped, percentiles 50/75/90/95 = {pc}")