from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ingest import load_config, load_data
from segments import add_segments, train_rows

cfg = load_config()
df = add_segments(load_data(cfg), cfg)
tc, y = cfg["data"]["time_col"], cfg["data"]["target"]
step = cfg["data"]["sampling_minutes"]
max_min = cfg["horizon"]["search_max_minutes"]
off = cfg["regimes"]["off_threshold"]
out = Path(cfg["outputs"]["dir"])
out.mkdir(exist_ok=True)

# training portion only, usable segments only
df = df[train_rows(df, cfg) & df["segment_ok"]].reset_index(drop=True)

drop = {tc, y, "segment", "segment_ok"} | set(cfg["features"]["exclude"])
feats = [c for c in df.columns if c not in drop]
X = df[feats].astype("float32")
nun = X.nunique()
X = X[list(nun[nun > 1].index)]
print("training rows:", len(df), "| non-constant features:", X.shape[1])

g = df.groupby("segment")
rows = []
for k in range(0, max_min // step + 1):
    yk = g[y].shift(-k)
    tk = g[tc].shift(-k)
    ok = (yk > off) & ((tk - df[tc]) == pd.Timedelta(minutes=k * step))
    if ok.sum() < 1000:
        continue
    rows.append(X[ok].corrwith(yk[ok]).rename(k * step))

curve = pd.DataFrame(rows)          # lag in minutes x features
absc = curve.abs()
best = absc.max().sort_values(ascending=False)
by_feature = pd.DataFrame({"best_lag_min": absc[best.index].idxmax(),
                           "best_abs_corr": best})
top = list(best.index[:50])
agg = absc[top].mean(axis=1)

by_feature.to_csv(out / "delta_t_by_feature.csv")
agg.rename("mean_abs_corr_top50").to_csv(out / "delta_t_curve.csv")
print("\ntop 15 features by max |corr|:\n", by_feature.head(15))
print("\nmean |corr| of top 50 features by lag (minutes):\n", agg.round(4).to_string())
print("\nlag with highest mean |corr| (min):", int(agg.idxmax()))
print("median best lag of top 50 features (min):", float(by_feature.loc[top, "best_lag_min"].median()))
print("curve range (max - min):", round(float(agg.max() - agg.min()), 4))

plt.figure(figsize=(7, 3.5))
plt.plot(agg.index, agg.values, marker="o", ms=3)
plt.xlabel("lag between input at t and thickness at t+lag (minutes)")
plt.ylabel("mean |corr|, top 50 features")
plt.tight_layout()
plt.savefig(out / "delta_t_curve.png", dpi=150)