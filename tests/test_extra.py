import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrics import block_bootstrap_ci  # noqa: E402
from postprocess import clip_nonneg  # noqa: E402
from test_pipeline import build  # noqa: E402


def test_forward_match_on_irregular_timestamps():
    minutes = [0, 1.9, 3.7, 4.6, 6.2, 8.1, 9.9, 11.5, 13.2, 15.0, 16.8, 18.9]
    t = pd.Timestamp("2024-01-01") + pd.to_timedelta(minutes, unit="m")
    n = len(t)
    y = np.arange(1, n + 1, dtype=float)
    df = pd.DataFrame({"t": t, "y": y, "sp": 1.0,
                       "a": np.random.default_rng(1).normal(size=n), "leak": y})
    sup, _ = build(df)
    dt, tol = pd.Timedelta(minutes=4), pd.Timedelta(minutes=1)
    expect = {}
    for ti in t:   # independent brute force: earliest row in [t+dt, t+dt+tol]
        cand = [(tj, yj) for tj, yj in zip(t, y) if ti + dt <= tj <= ti + dt + tol]
        if cand:
            expect[ti] = min(cand)[1]
    assert set(sup["t"]) == set(expect)
    for _, r in sup.iterrows():
        assert r["y_target"] == expect[r["t"]]
    # origin at minute 0: rows at 3.7 and 4.6 -> forward picks 4.6 (y=4), nearest would pick 3.7
    assert sup.loc[sup["t"] == t[0], "y_target"].iloc[0] == 4.0


def test_block_bootstrap_is_wider_for_autocorrelated_data():
    rng = np.random.default_rng(3)
    s = lfilter([1.0], [1.0, -0.9], rng.normal(size=5000))
    _, lo1, hi1 = block_bootstrap_ci(s, block=1, n_boot=300)
    _, lo2, hi2 = block_bootstrap_ci(s, block=200, n_boot=300)
    assert (hi2 - lo2) > 2 * (hi1 - lo1)


def test_clip_nonneg_has_no_negatives_and_keeps_positives():
    Q = np.array([[-3.0, -1.0, 0.0, 2.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0]])
    C = clip_nonneg(Q)
    assert C.shape == Q.shape and (C >= 0).all()
    assert np.array_equal(C[1], Q[1])
    assert (np.diff(C, axis=1) >= 0).all()