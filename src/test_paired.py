"""Paired CRPS comparison on the test split: probabilistic models vs
constant-sigma baselines (95% block bootstrap). Post-hoc, no refitting.

Run: .venv\\Scripts\\python.exe src\\test_paired.py
Negative difference = the first model is better.
"""
import joblib
import numpy as np
import xgboost as xgb
from scipy.stats import norm

from baselines import SETPOINT_COL, _dirs, load_split
from figures import boot_ci
from ingest import load_config
from metrics import DEFAULT_TAUS, crps_quantiles
from postprocess import clip_nonneg
from test_eval import check_manifest

GROUPS = ["all", "steady", "recipe_change", "startup", "off"]


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    check_manifest()
    va, te = load_split(cfg, "val"), load_split(cfg, "test")
    taus = np.asarray(DEFAULT_TAUS, float)
    X = te["X"]
    y = te["y"].to_numpy(float)
    ynow = te["meta"]["y_now"].to_numpy(float)
    ok = ~np.isnan(ynow)
    rt = te["meta"]["regime_target"].to_numpy()
    sp = X[SETPOINT_COL].to_numpy(float)

    d = joblib.load(art / "preds" / "test_q.joblib")
    assert (d["ok"] == ok).all(), "row mismatch with test_q.joblib"
    base = joblib.load(art / "preds" / "baselines_val.joblib")
    sig_p = float(base["sigma_persistence"])
    yv = va["y"].to_numpy(float)
    okv = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
    pv = base["val"]["XGBoost A, residual to setpoint"]
    sig_x = float(np.std(yv[okv] - pv[okv]))
    mdl = xgb.XGBRegressor()
    mdl.load_model(art / "models" / "xgb_a_setpoint.json")
    ps = mdl.predict(X, iteration_range=(0, mdl.best_iteration + 1)) + sp
    z = norm.ppf(taus)[None, :]
    models = {
        "NGBoost": d["models"]["NGBoost (frozen, 5 seeds)"],
        "LightGBM": d["models"]["LightGBM quantile"],
        "XGBoost A + constant sigma": clip_nonneg(ps[:, None] + sig_x * z),
        "Persistence + constant sigma": clip_nonneg(ynow[:, None] + sig_p * z),
    }
    sc = {}
    for name, Q in models.items():
        s = np.zeros(len(y))
        s[ok] = crps_quantiles(y[ok], np.sort(Q[ok], axis=1), taus)
        sc[name] = s
    masks = {g: (ok if g == "all" else ok & (rt == g)) for g in GROUPS}
    pairs = [("NGBoost", "XGBoost A + constant sigma"),
             ("NGBoost", "Persistence + constant sigma"),
             ("LightGBM", "XGBoost A + constant sigma"),
             ("LightGBM", "Persistence + constant sigma")]
    print("Paired CRPS difference on the test split (95% block bootstrap; "
          "negative = first model better)")
    for a, b in pairs:
        diff = sc[a] - sc[b]
        print(f"\n{a} minus {b}")
        for g in GROUPS:
            m, lo, hi = boot_ci(diff, masks[g])
            ref = boot_ci(sc[b], masks[g])[0]
            print(f"  {g:14s} {m:+.3f} ({lo:+.3f} to {hi:+.3f})  "
                  f"= {100 * m / ref:+.0f}% of the baseline's CRPS")


if __name__ == "__main__":
    main()