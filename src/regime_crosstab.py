"""Read-only: where do the 95% misses fall, by regime now vs regime at target?"""
import joblib
import numpy as np
import pandas as pd

from baselines import _dirs
from ingest import load_config

cfg = load_config("config.yaml")
dt, art = _dirs(cfg)
d = joblib.load(art / "preds" / "test_q.joblib")
taus = np.asarray(d["taus"], float)
y = np.asarray(d["y"], float)
ok = np.asarray(d["ok"], bool)
Q = np.sort(np.asarray(d["models"]["NGBoost (frozen, 5 seeds)"], float), axis=1)
lo, hi = (int(np.argmin(np.abs(taus - t))) for t in (0.025, 0.975))
df = pd.DataFrame({"now": d["regime_now"], "target": d["regime_target"],
                   "miss": ((y < Q[:, lo]) | (y > Q[:, hi])).astype(int)})[ok]
print("rows by regime now (down) and regime at target (across):")
print(pd.crosstab(df.now, df.target, margins=True))
print("\n95% misses in the same cells:")
print(pd.crosstab(df.now, df.target, values=df.miss, aggfunc="sum", margins=True))
print(f"\nshare of rows whose regime changes before the target: {(df.now != df.target).mean():.3f}")
print(f"share of all misses that are on a changing row: {df.miss[df.now != df.target].sum() / df.miss.sum():.3f}")