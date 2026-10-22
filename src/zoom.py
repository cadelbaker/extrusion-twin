import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ingest import load_config, load_data

cfg = load_config()
df = load_data(cfg)
tc, y = cfg["data"]["time_col"], cfg["data"]["target"]
start = pd.Timestamp("2019-02-10")
w = df[(df[tc] >= start) & (df[tc] < start + pd.Timedelta(days=3))]
plt.figure(figsize=(10, 3))
plt.plot(w[tc], w[y], lw=0.8)
plt.ylabel(y)
plt.tight_layout()
plt.savefig("outputs/zoom.png", dpi=150)