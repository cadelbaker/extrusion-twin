"""Choose the signals that get rolling features (top-K by XGBoost gain)."""
import argparse
import json
from pathlib import Path

import xgboost as xgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--model", default="artifacts/dt10/models/xgb_a_setpoint.json")
    ap.add_argument("--out", default="artifacts/rolling_columns.json")
    args = ap.parse_args()
    m = xgb.XGBRegressor()
    m.load_model(args.model)
    score = m.get_booster().get_score(importance_type="gain")
    top = sorted(score, key=score.get, reverse=True)[:args.k]
    Path(args.out).write_text(json.dumps(top, indent=1))
    print(f"wrote {len(top)} columns to {args.out}")
    print(top[:10])


if __name__ == "__main__":
    main()