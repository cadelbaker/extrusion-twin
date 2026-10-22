import pandas as pd

from ingest import load_config, load_data

cfg = load_config()
df = load_data(cfg)
tc = cfg["data"]["time_col"]
y = cfg["data"]["target"]
gap = df[tc].diff()

for m in [5, 10, 30, 60, 360, 1440]:
    print(f"gaps > {m} min:", int((gap > pd.Timedelta(minutes=m)).sum()))

seg = (gap > pd.Timedelta(minutes=10)).cumsum()
print("segments (gap > 10 min):", seg.nunique())
print("segment length summary (rows):\n", seg.value_counts().describe())

idx = gap.nlargest(10).index
print("10 longest gaps:\n", pd.DataFrame({"time": df.loc[idx, tc], "gap": gap[idx]}))

print("target == 0 rows:", int((df[y] == 0).sum()))
print("target > 200 rows:", int((df[y] > 200).sum()))