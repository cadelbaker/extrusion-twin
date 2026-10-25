"""Print the readings outside the 95% band inside a time window (UTC).

Run: .venv\\Scripts\\python.exe src\\list_alerts.py "2019-05-18 07:00" "2019-05-18 08:00"
"""
import sys

import pandas as pd

start, end = sys.argv[1], sys.argv[2]
df = pd.read_csv("outputs/replay_val.csv", parse_dates=["time"])
w = df[(df.time >= start) & (df.time <= end)]
bad = w[w.outside95 == 1]
print(f"{len(bad)} of {len(w)} readings outside the band")
cols = ["time", "regime_now", "measured", "lower95", "upper95"]
print(bad[cols].to_string(index=False))