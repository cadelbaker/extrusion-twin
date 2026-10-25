"""List 60-minute windows of the replay file with the most readings
outside the 95% band, for picking a demo time range.

Run: .venv\\Scripts\\python.exe src\\find_alert_windows.py
"""
import pandas as pd

df = pd.read_csv("outputs/replay_val.csv", parse_dates=["time"])
df["hour"] = df["time"].dt.floor("60min")
g = df.groupby("hour").agg(n=("outside95", "size"),
                           outside=("outside95", "sum"))
g["share"] = (g.outside / g.n).round(2)
g = g[g.n >= 20].sort_values("outside", ascending=False).head(8)
print("Best windows (UTC), start of each hour:")
print(g.to_string())
print("\nAdd 60 min to each start for the end of the range.")