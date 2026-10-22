from pathlib import Path

import numpy as np
import pandas as pd

from ingest import load_config, load_data
from segments import add_segments, train_rows

cfg = load_config()
df = add_segments(load_data(cfg), cfg)
tc, y = cfg["data"]["time_col"], cfg["data"]["target"]
step = cfg["data"]["sampling_minutes"]
rg = cfg["regimes"]
off = rg["off_threshold"]
out = Path(cfg["outputs"]["dir"])
out.mkdir(exist_ok=True)

g = df.groupby("segment")
prev_y = g[y].shift(1)
startup_ev = (prev_y <= off) & (df[y] > off)

recipe_ev = pd.Series(False, index=df.index)
for col in rg["recipe_cols"]:
    d = g[col].diff().abs()
    ev = (d > rg["recipe_tol"]) & (prev_y > off) & (df[y] > off)
    print(f"recipe events from {col}: {int(ev.sum())}")
    recipe_ev |= ev
print("recipe events (any column):", int(recipe_ev.sum()))
print("startup events (off -> running):", int(startup_ev.sum()))

tr = df[train_rows(df, cfg) & df["segment_ok"]]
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


for name, ev in [("startup", startup_ev), ("recipe change", recipe_ev)]:
    s, skipped = settle_minutes(tr, ev)
    print(f"\n{name}: {len(s)} events used, {skipped} skipped (training portion)")
    if len(s):
        print("  settle time (min), percentiles 50/75/90/95:", np.percentile(s, [50, 75, 90, 95]).round(1))

if rg.get("startup_minutes") is None or rg.get("recipe_change_minutes") is None:
    print("\nSet regimes.startup_minutes and regimes.recipe_change_minutes in config.yaml, then rerun to write labels.")
    raise SystemExit


def minutes_since(mask):
    last = df[tc].where(mask).groupby(df["segment"]).ffill()
    return (df[tc] - last).dt.total_seconds() / 60


since_start = minutes_since(startup_ev)
since_recipe = minutes_since(recipe_ev)
label = np.where(df[y].isna(), "missing",
        np.where(df[y] <= off, "off",
        np.where(since_start <= rg["startup_minutes"], "startup",
        np.where(since_recipe <= rg["recipe_change_minutes"], "recipe_change", "steady"))))

res = pd.DataFrame({tc: df[tc], "segment": df["segment"],
                    "segment_ok": df["segment_ok"], "regime": label})
res.to_csv(out / "regime_labels.csv", index=False)
print("\nregime counts:\n", res["regime"].value_counts())
print((res["regime"].value_counts(normalize=True) * 100).round(1))