import pandas as pd

d = pd.read_csv("outputs/replay_test.csv", parse_dates=["time"])
d["run"] = (d.outside95 != d.outside95.shift()).cumsum()
d["err"] = (d.measured - d.pred_median).abs()

print("RED candidates: longest runs outside the 95% band")
r = d[d.outside95 == 1].groupby("run").agg(
    start=("time", "min"), end=("time", "max"), n=("time", "size"),
    regime=("regime_now", lambda s: s.mode()[0]),
    max_err=("err", "max"))
print(r.sort_values("n", ascending=False).head(8).to_string())

print("\nBLUE candidates: longest steady stretches with no alerts")
ok = d[d.outside95 == 0].groupby("run").agg(
    start=("time", "min"), end=("time", "max"), n=("time", "size"),
    regime=("regime_now", lambda s: s.mode()[0]))
print(ok[ok.regime == "steady"].sort_values("n", ascending=False).head(5).to_string())