"""Compare output tables rebuilt in a fresh clone with the recorded ones.

Run: .venv\\Scripts\\python.exe src\\compare_repro.py outputs ..\\extrusion-twin-repro\\outputs
Files tracked in git are skipped (they are identical by construction).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TRACKED = {"ablation_val.csv", "calibration_recipe_test.csv", "calibration_regime_seen_test.csv",
           "shap_log_width95.csv", "shap_median_minus_setpoint.csv", "test_baselines.csv",
           "test_results.csv"}
ATOL, RTOL = 1e-3, 1e-4


def compare(a, b):
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False, f"shape or columns differ: {a.shape} vs {b.shape}"
    worst, worst_col, bad = 0.0, "", 0
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            ok = np.isclose(xv, yv, atol=ATOL, rtol=RTOL, equal_nan=True)
            d = np.abs(xv - yv)
            d = d[~np.isnan(d)]
            if d.size and d.max() > worst:
                worst, worst_col = float(d.max()), c
        else:
            ok = (x.astype(str) == y.astype(str)).to_numpy()
        bad += int((~ok).sum())
    return bad == 0, f"max |diff| {worst:.2e} in '{worst_col}', {bad} cells beyond tolerance"


def main():
    orig, new = Path(sys.argv[1]), Path(sys.argv[2])
    names = sorted(p.name for p in new.glob("*.csv") if p.name not in TRACKED)
    n_ok = 0
    for n in names:
        if not (orig / n).exists():
            print(f"NEW   {n}: not in the original outputs")
            continue
        ok, msg = compare(pd.read_csv(orig / n), pd.read_csv(new / n))
        n_ok += ok
        print(f"{'OK   ' if ok else 'DIFF '} {n}: {msg}")
    print(f"\n{n_ok} of {len(names)} rebuilt tables match within atol {ATOL}, rtol {RTOL}")


if __name__ == "__main__":
    main()