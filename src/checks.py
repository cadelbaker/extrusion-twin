"""Input checks for the extrusion data: columns, timestamps, units. Run: .venv\\Scripts\\python.exe src\\checks.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ingest import load_config, load_data

SETPOINT_COL = "ST110_VAREx_0_SDickeSoll"


def run_checks(cfg):
    problems, notes = [], []
    path = Path(cfg["data"]["path"])
    if not path.exists():
        return [f"data file not found: {path}"], notes
    try:
        df = load_data(cfg)
    except Exception as e:
        return [f"could not load data (check date_format in config.yaml): {e}"], notes

    target, tcol = cfg["data"]["target"], cfg["data"]["time_col"]
    needed = [target, tcol, SETPOINT_COL] + list(cfg["regimes"]["recipe_cols"])
    needed += list(cfg["features"]["exclude"])
    missing = [c for c in dict.fromkeys(needed) if c not in df.columns]
    if missing:
        problems.append(f"missing columns: {missing}")
        return problems, notes
    notes.append(f"{len(df)} rows, {df.shape[1]} columns")

    t = df[tcol]
    if t.isna().any():
        problems.append(f"{int(t.isna().sum())} unparseable timestamps")
    dup = int(t.duplicated().sum())
    if dup:
        notes.append(f"WARN {dup} duplicated timestamps")
    gaps = t.diff().dt.total_seconds().div(60).dropna()
    notes.append(f"median step {gaps.median():.2f} min, largest gap {gaps.max():.0f} min, "
                 f"gaps over {cfg['data']['max_gap_minutes']} min: {int((gaps > cfg['data']['max_gap_minutes']).sum())}")
    if not 1.0 <= gaps.median() <= 5.0:
        problems.append(f"unexpected sampling step {gaps.median():.2f} min (expected about 2.2)")

    y = pd.to_numeric(df[target], errors="coerce")
    if y.isna().mean() > 0.05:
        problems.append(f"target is missing or non-numeric in {y.isna().mean():.1%} of rows")
    if (y < 0).any():
        problems.append(f"{int((y < 0).sum())} negative target values (thickness cannot be negative)")
    if y.max() > 2000:
        problems.append(f"target max {y.max():.0f} is above 2000: check units")
    notes.append(f"target range {y.min():.1f} to {y.max():.1f}; zeros (line off): {(y == 0).mean():.1%}")
    sp = pd.to_numeric(df[SETPOINT_COL], errors="coerce")
    if sp.isna().mean() > 0.05:
        problems.append("setpoint column is missing or non-numeric in more than 5% of rows")
    notes.append(f"setpoint range {sp.min():.1f} to {sp.max():.1f}")
    return problems, notes


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    problems, notes = run_checks(cfg)
    for n in notes:
        print("  ", n)
    if problems:
        print("\nFAILED:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\nAll input checks passed.")