"""Does clipping the quantiles at 0 help? (validation, all three methods)

Run: .venv\\Scripts\\python.exe src\\clip_check.py
"""
import joblib
import numpy as np
import pandas as pd

from baselines import _dirs, load_split
from figures import persistence_quantiles
from ingest import load_config
from metrics import DEFAULT_TAUS, crps_quantiles

cfg = load_config("config.yaml")
dt, art = _dirs(cfg)
tr, va = load_split(cfg, "train"), load_split(cfg, "val")
taus = np.asarray(DEFAULT_TAUS, float)
y = va["y"].to_numpy(float)
ok = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
print("min target: train", float(tr["y"].min()), " val", float(y.min()))

preds = {
    "NGBoost": joblib.load(art / "preds" / "ngb_final_val.joblib")["val_q"],
    "LightGBM": joblib.load(art / "preds" / "baselines_prob_val.joblib")["val_q"],
    "Persistence": persistence_quantiles(tr, va, taus),
}
masks = {"all": ok, "off (y=0)": ok & (y <= 0), "running": ok & (y > 0)}
rows = []
for name, Q in preds.items():
    Q = np.sort(np.asarray(Q, float), axis=1)
    for clip in (False, True):
        Qc = np.maximum(Q, 0.0) if clip else Q
        for mk, m in masks.items():
            c = crps_quantiles(y[m], Qc[m], taus)
            cov = np.mean((y[m] >= Qc[m, 0]) & (y[m] <= Qc[m, -1]))
            rows.append({"model": name, "clipped": clip, "rows": mk,
                         "crps": round(float(np.mean(c)), 3),
                         "cov95": round(float(cov), 3),
                         "width95": round(float(np.mean(Qc[m, -1] - Qc[m, 0])), 1)})
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string(index=False))