"""Export the replay file for the digital twin (validation period for now).

Run: .venv\\Scripts\\python.exe src\\export_replay.py
Writes outputs/replay_val.csv: one row per forecast target time with the
measured thickness, the NGBoost median and the 50/80/90/95% quantile band.
"""
from pathlib import Path

from postprocess import clip_nonneg

import joblib
import numpy as np
import pandas as pd

from baselines import _dirs, load_split
from ingest import load_config
from metrics import DEFAULT_TAUS


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    va = load_split(cfg, "val")
    taus = np.asarray(DEFAULT_TAUS, float)
    Q = np.sort(np.asarray(
        joblib.load(art / "preds" / "ngb_final_val.joblib")["val_q"],
        float), axis=1)
    Q = clip_nonneg(Q)
    meta = va["meta"].reset_index(drop=True)

    def q(t):
        return Q[:, int(np.argmin(np.abs(taus - t)))]

    t_target = (pd.to_datetime(meta["Datum"])
                + pd.to_timedelta(meta["lag_minutes"], unit="m"))
    df = pd.DataFrame({
        "time": t_target.dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "segment": meta["segment"].to_numpy(),
        "regime_now": meta["regime_now"].to_numpy(),
        "measured": va["y"].to_numpy(float),
        "pred_median": q(0.5),
        "lower95": q(0.025), "upper95": q(0.975),
        "lower80": q(0.1), "upper80": q(0.9),
        "lower50": q(0.25), "upper50": q(0.75),
    })
    df["outside95"] = ((df.measured < df.lower95)
                       | (df.measured > df.upper95)).astype(int)
    df = df.drop_duplicates("time").sort_values("time").round(3)
    out = Path(cfg["outputs"]["dir"])
    out.mkdir(exist_ok=True)
    path = out / "replay_val.csv"
    df.to_csv(path, index=False)
    print(f"wrote {path}: {len(df)} rows, {df.time.iloc[0]} to "
          f"{df.time.iloc[-1]}, share outside the 95% band "
          f"{df.outside95.mean():.3f}")
    print(df.head(3).to_string(index=False))


if __name__ == "__main__":
    main()