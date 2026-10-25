"""Collect the horizon sweep into one table (validation, final ensembles).

Run: .venv\\Scripts\\python.exe src\\sweep_table.py
"""
from pathlib import Path

import pandas as pd

HORIZONS = [2, 10, 30, 60]


def main():
    rows = []
    for dt in HORIZONS:
        d = Path("outputs") if dt == 10 else Path(f"outputs_dt{dt}")
        p = d / "ngb_final.csv"
        if not p.exists():
            print(f"missing {p}")
            continue
        t = pd.read_csv(p)
        e = t[t.model.str.startswith("ensemble")].iloc[0]
        g = t[t.model.str.startswith("LightGBM")].iloc[0]
        rows.append({"dt_min": dt,
                     "ngb_crps": e.crps, "ngb_cov95": e.cov95,
                     "ngb_width95": e.width95, "ngb_mae": e.mae,
                     "lgb_crps": g.crps, "lgb_cov95": g.cov95,
                     "lgb_width95": g.width95, "lgb_mae": g.mae})
    tab = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(tab.to_string(index=False))
    tab.to_csv(Path("outputs") / "dt_sweep.csv", index=False)


if __name__ == "__main__":
    main()