import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocess import embargo_minutes, fit_preprocessor, make_supervised, split_by_time  # noqa: E402
from segments import add_segments  # noqa: E402

CFG = {
    "data": {"time_col": "t", "target": "y", "sampling_minutes": 2,
             "max_gap_minutes": 10, "min_segment_rows": 5},
    "horizon": {"delta_t_minutes": 4, "target_tolerance_minutes": 1},
    "split": {"train": 0.6, "val": 0.2, "test": 0.2, "embargo_minutes": None},
    "features": {"exclude": ["leak"], "rolling_minutes": [4]},
    "regimes": {"off_threshold": 0.0, "startup_minutes": 4, "recipe_change_minutes": 4,
                "recipe_cols": ["sp"], "recipe_tol": 0.5},
}


def make_df():
    rng = np.random.default_rng(0)
    t1 = pd.date_range("2024-01-01", periods=100, freq="2min")
    t2 = pd.date_range(t1[-1] + pd.Timedelta(minutes=90), periods=100, freq="2min")
    y = np.arange(1, 201, dtype=float)
    return pd.DataFrame({"t": t1.append(t2), "y": y,
                         "sp": (np.arange(200) // 20).astype(float),
                         "a": rng.normal(size=200), "leak": y})


def build(df):
    return make_supervised(add_segments(df, CFG), CFG)


def test_target_alignment_and_no_pair_crosses_a_gap():
    df = make_df()
    sup, _ = build(df)
    dt = pd.Timedelta(minutes=4)
    raw = df.set_index("t")["y"]
    assert (sup["t"] + dt).isin(raw.index).all()
    assert np.allclose(sup["y_target"].to_numpy(), raw.loc[sup["t"] + dt].to_numpy())
    assert len(sup) == 196      # last two rows of each segment have no target


def test_split_order_and_embargo():
    sup, _ = build(make_df())
    parts, _ = split_by_time(sup, CFG)
    emb = pd.Timedelta(minutes=embargo_minutes(CFG))
    assert emb == pd.Timedelta(minutes=8)
    assert parts["val"]["t"].min() - parts["train"]["t"].max() >= emb
    assert parts["test"]["t"].min() - parts["val"]["t"].max() >= emb
    assert parts["train"]["t"].max() + pd.Timedelta(minutes=4) < parts["val"]["t"].min()


def test_excluded_columns_and_train_only_fit():
    sup, feats = build(make_df())
    assert not ({"leak", "y", "t", "y_target"} & set(feats))
    parts, _ = split_by_time(sup, CFG)
    prep = fit_preprocessor(parts["train"], feats)
    assert prep["median"]["a"] == parts["train"]["a"].median()