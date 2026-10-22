from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ingest import load_config, load_data

cfg = load_config()
df = load_data(cfg)
out = Path(cfg["outputs"]["dir"])
out.mkdir(exist_ok=True)
target = cfg["data"]["target"]
tc = cfg["data"].get("time_col")

print("shape:", df.shape)
print("first 15 columns:", list(df.columns[:15]))

audit = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "n_missing": df.isna().sum(),
    "pct_missing": (df.isna().mean() * 100).round(2),
    "n_unique": df.nunique(),
})
audit["constant"] = audit["n_unique"] <= 1
audit.to_csv(out / "column_audit.csv")
print("non-numeric columns:", list(audit.index[audit["dtype"] == "object"]))
print("constant columns:", int(audit["constant"].sum()))
print("columns with >50% missing:", int((audit["pct_missing"] > 50).sum()))

cands = [c for c in df.columns if "dicke" in c.lower() or "thick" in c.lower()]
pd.Series(cands, name="column").to_csv(out / "thickness_related_columns.csv", index=False)
print("thickness-related columns (leakage review):", len(cands))

print("target missing:", int(df[target].isna().sum()))
print("target summary:\n", df[target].describe())

if tc:
    print("time range:", df[tc].min(), "to", df[tc].max())
    dt = df[tc].diff().dropna()
    print("duplicate timestamps:", int(df[tc].duplicated().sum()))
    print("sampling interval (mode):", dt.mode().iloc[0])
    print("interval summary:\n", dt.describe())

step = max(len(df) // 5000, 1)
x = df[tc].iloc[::step] if tc else df.index[::step]
plt.figure(figsize=(10, 3))
plt.plot(x, df[target].iloc[::step], lw=0.6)
plt.ylabel(target)
plt.tight_layout()
plt.savefig(out / "target_over_time.png", dpi=150)
print("saved outputs to", out)