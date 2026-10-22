from ingest import load_config, load_data
from segments import add_segments

cfg = load_config()
df = add_segments(load_data(cfg), cfg)
tc = cfg["data"]["time_col"]
d = df.groupby("segment")[tc].diff().dropna().dt.total_seconds() / 60
d = d[d <= cfg["data"]["max_gap_minutes"]]
print("interval inside segments (minutes), % of rows:")
print((d.round().value_counts(normalize=True).sort_index() * 100).round(1))