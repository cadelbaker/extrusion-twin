"""Descriptive calibration of the frozen NGBoost and LightGBM on the test split,
by regime x (setpoint seen / unseen in training) and by recipe (setpoint value).

Diagnostic only: nothing here may change a model, setting or threshold.
Run: .venv\\Scripts\\python.exe src\\calib_recipe.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from baselines import SETPOINT_COL, _dirs, load_split
from figures import boot_ci
from ingest import load_config
from metrics import crps_quantiles
from test_eval import check_manifest

MODELS = {"NGBoost": "NGBoost (frozen, 5 seeds)", "LightGBM": "LightGBM quantile"}
REGIMES = ["steady", "recipe_change", "startup", "off"]


def idx(taus, t):
    return int(np.argmin(np.abs(taus - t)))


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    check_manifest()
    te, tr = load_split(cfg, "test"), load_split(cfg, "train")
    d = joblib.load(art / "preds" / "test_q.joblib")
    taus = np.asarray(d["taus"], float)
    y = np.asarray(d["y"], float)
    ok = np.asarray(d["ok"], bool)
    rt = np.asarray(d["regime_target"])
    sp = te["X"][SETPOINT_COL].to_numpy(float)
    seen = np.isin(sp, np.unique(tr["X"][SETPOINT_COL].to_numpy(float)))
    i025, i975, i10, i90 = (idx(taus, t) for t in (0.025, 0.975, 0.10, 0.90))

    df = pd.DataFrame({"setpoint": sp, "regime": rt, "seen": np.where(seen, "seen", "unseen")})
    full = {}
    for m, key in MODELS.items():
        Q = np.sort(np.asarray(d["models"][key], float), axis=1)
        c95 = ((y >= Q[:, i025]) & (y <= Q[:, i975])).astype(float)
        c80 = ((y >= Q[:, i10]) & (y <= Q[:, i90])).astype(float)
        crps = np.zeros(len(y))
        crps[ok] = crps_quantiles(y[ok], Q[ok], taus)
        df[f"{m}_cov95"], df[f"{m}_cov80"] = c95, c80
        df[f"{m}_width95"] = Q[:, i975] - Q[:, i025]
        df[f"{m}_crps"] = crps
        full[m] = c95
    df = df[ok].copy()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    rows = []
    for reg in REGIMES + ["all"]:
        for sn in ["seen", "unseen", "both"]:
            mask = ok.copy()
            if reg != "all":
                mask &= rt == reg
            if sn != "both":
                mask &= seen == (sn == "seen")
            n = int(mask.sum())
            if n == 0:
                continue
            r = {"regime": reg, "setpoint": sn, "n": n}
            for m in MODELS:
                mean, lo, hi = boot_ci(full[m], mask)
                r[f"{m}_cov95"] = round(mean, 3)
                r[f"{m}_ci"] = f"{lo:.3f}-{hi:.3f}"
                r[f"{m}_width95"] = round(float(df.loc[mask[ok], f"{m}_width95"].mean()), 1)
            rows.append(r)
    t1 = pd.DataFrame(rows)
    print("\n95% coverage by regime and whether the setpoint was seen in training (block-bootstrap CI)")
    print(t1.to_string(index=False))

    g = df.groupby("setpoint")
    t2 = g.agg(n=("regime", "size"),
               share_transition=("regime", lambda s: float((s != "steady").mean())),
               seen=("seen", "first"),
               **{f"{m}_cov95": (f"{m}_cov95", "mean") for m in MODELS},
               **{f"{m}_cov80": (f"{m}_cov80", "mean") for m in MODELS},
               **{f"{m}_crps": (f"{m}_crps", "mean") for m in MODELS}).reset_index()
    big = t2[t2["n"] >= 100].sort_values("NGBoost_cov95")
    print(f"\nRecipes (setpoint values) with at least 100 test rows: {len(big)} of {len(t2)}")
    print("Lowest NGBoost 95% coverage:")
    print(big.head(12).round(3).to_string(index=False))
    print("Highest NGBoost 95% coverage:")
    print(big.tail(5).round(3).to_string(index=False))
    share = (big["NGBoost_cov95"] < 0.93).mean()
    print(f"\nShare of those recipes with NGBoost 95% coverage below 0.93: {share:.2f}")
    print(f"Spearman, NGBoost 95% coverage vs share of transition rows: "
          f"{big['NGBoost_cov95'].corr(big['share_transition'], method='spearman'):.2f}")
    out = Path(cfg["outputs"]["dir"])
    out.mkdir(exist_ok=True)
    t1.to_csv(out / "calibration_regime_seen_test.csv", index=False)
    t2.to_csv(out / "calibration_recipe_test.csv", index=False)
    print("\nWrote outputs\\calibration_regime_seen_test.csv and calibration_recipe_test.csv")


if __name__ == "__main__":
    main()