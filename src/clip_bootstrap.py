"""Paired block-bootstrap of CRPS (NGBoost minus LightGBM), clipped at 0.

Negative = NGBoost better. Validation only.
Run: .venv\\Scripts\\python.exe src\\clip_bootstrap.py
"""
import joblib
import numpy as np

from baselines import _dirs, load_split
from figures import boot_ci
from ingest import load_config
from metrics import DEFAULT_TAUS, crps_quantiles

cfg = load_config("config.yaml")
dt, art = _dirs(cfg)
va = load_split(cfg, "val")
taus = np.asarray(DEFAULT_TAUS, float)
y = va["y"].to_numpy(float)
ok = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
rt = va["meta"]["regime_target"].to_numpy()

def clipped(p):
    Q = np.sort(np.asarray(joblib.load(art / "preds" / p)["val_q"], float),
                axis=1)
    return np.maximum(Q, 0.0)

Qn = clipped("ngb_final_val.joblib")
Ql = clipped("baselines_prob_val.joblib")
sn = np.zeros(len(y))
sl = np.zeros(len(y))
sn[ok] = crps_quantiles(y[ok], Qn[ok], taus)
sl[ok] = crps_quantiles(y[ok], Ql[ok], taus)
d = sn - sl
print("CRPS difference NGBoost - LightGBM (clipped), 95% block-bootstrap CI")
for g in ["all", "steady", "recipe_change", "startup", "off"]:
    m = ok if g == "all" else ok & (rt == g)
    mean, lo, hi = boot_ci(d, m)
    print(f"{g:14s} n={int(m.sum()):6d}  diff {mean:+.3f}  ({lo:+.3f} to {hi:+.3f})")