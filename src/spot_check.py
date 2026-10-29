"""Spot check: 20 test rows recomputed independently from the raw data.

Run: .venv\\Scripts\\python.exe src\\spot_check.py
Per row: raw target (first obs >= t+dt in the same segment), lag, y_now,
4 raw features vs the model matrix, and the stored replay prediction.
"""
import numpy as np
import pandas as pd

from baselines import load_split
from ingest import load_config, load_data
from segments import add_segments

SEED = 7
N = 20


def main():
    cfg = load_config("config.yaml")
    tc, y = cfg["data"]["time_col"], cfg["data"]["target"]
    dt = pd.Timedelta(minutes=cfg["horizon"]["delta_t_minutes"])
    tol = pd.Timedelta(minutes=cfg["horizon"]["target_tolerance_minutes"])

    raw = add_segments(load_data(cfg), cfg)
    raw[tc] = pd.to_datetime(raw[tc])
    te = load_split(cfg, "test")
    meta = te["meta"].reset_index(drop=True)
    meta[tc] = pd.to_datetime(meta[tc])
    X = te["X"].reset_index(drop=True)
    ys = np.asarray(te["y"], float)
    rep = pd.read_csv("outputs/replay_test.csv").drop_duplicates("time").set_index("time")

    rng = np.random.default_rng(SEED)
    pick = []
    for _, g in meta.groupby("regime_now"):          # 2 per regime first
        pick += list(rng.choice(g.index.to_numpy(), size=min(2, len(g)), replace=False))
    rest = np.setdiff1d(meta.index.to_numpy(), pick)
    pick += list(rng.choice(rest, size=N - len(pick), replace=False))
    pick = sorted(int(i) for i in pick)

    shared = [c for c in X.columns if c in raw.columns and c not in (tc, y)]
    fsel = list(rng.choice(shared, size=min(4, len(shared)), replace=False))
    print("features checked against raw:", fsel)

    rows = []
    for i in pick:
        t, s = meta.at[i, tc], meta.at[i, "segment"]
        seg = raw[raw["segment"] == s]
        now = seg[seg[tc] == t]
        cand = seg[(seg[tc] >= t + dt) & (seg[tc] <= t + dt + tol)].sort_values(tc)
        y_raw = cand[y].iloc[0] if len(cand) else np.nan
        lag_raw = (cand[tc].iloc[0] - t).total_seconds() / 60 if len(cand) else np.nan
        ynow_raw = now[y].iloc[0] if len(now) else np.nan
        key = (t + pd.to_timedelta(meta.at[i, "lag_minutes"], unit="m")).strftime("%Y-%m-%dT%H:%M:%S")
        r = rep.loc[key] if key in rep.index else None

        feat_ok = True
        for f in fsel:
            v = now[f].iloc[0] if len(now) else np.nan
            if pd.notna(v):
                feat_ok &= abs(float(v) - float(X.at[i, f])) <= 1e-3 * max(1.0, abs(float(v)))
        both_nan = pd.isna(ynow_raw) and pd.isna(meta.at[i, "y_now"])
        checks = {
            "origin_found": len(now) == 1,
            "target": bool(abs(y_raw - ys[i]) < 1e-3),
            "lag": bool(abs(lag_raw - meta.at[i, "lag_minutes"]) < 1e-6),
            "y_now": bool(both_nan or abs(ynow_raw - meta.at[i, "y_now"]) < 1e-3),
            "features": bool(feat_ok),
            "replay_meas": r is not None and abs(r["measured"] - ys[i]) <= 6e-4,
            "outside95": r is not None and int((r["measured"] < r["lower95"])
                                               or (r["measured"] > r["upper95"])) == int(r["outside95"]),
            "band_order": r is not None and bool(
                r["lower95"] <= r["lower80"] <= r["lower50"] <= r["pred_median"]
                <= r["upper50"] <= r["upper80"] <= r["upper95"]),
        }
        rows.append({"row": i, "origin": t, "segment": s, "regime": meta.at[i, "regime_now"],
                     "target_time": key, "lag": round(lag_raw, 2), "y_raw": y_raw,
                     "y_stored": round(ys[i], 3),
                     "median": None if r is None else r["pred_median"],
                     "lo95": None if r is None else r["lower95"],
                     "hi95": None if r is None else r["upper95"],
                     **{k: ("ok" if v else "FAIL") for k, v in checks.items()}})

    out = pd.DataFrame(rows)
    out.to_csv("outputs/spot_check.csv", index=False)
    print(out.to_string(index=False))
    cols = ["origin_found", "target", "lag", "y_now", "features", "replay_meas", "outside95", "band_order"]
    bad = int((out[cols] == "FAIL").sum().sum())
    print(f"\n{len(out)} rows, {bad} failed checks of {len(out) * len(cols)}")


if __name__ == "__main__":
    main()