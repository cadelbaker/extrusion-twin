import numpy as np
import pandas as pd

from rolling import add_rolling


def frame(n=20):
    t = pd.date_range("2025-01-01", periods=n, freq="2min")
    seg = [0] * 10 + [1] * (n - 10)
    return pd.DataFrame({"t": t, "segment": seg, "a": np.arange(n, dtype=float)})


def test_window_mean_and_delta():
    out = add_rolling(frame(), ["a"], [6], "t")
    assert out["a__mean6"].iloc[5] == 4.0       # rows 3, 4, 5
    assert out["a__delta6"].iloc[5] == 2.0      # 5 - 3


def test_no_future_information():
    df = frame()
    df2 = df.copy()
    df2.loc[12:, "a"] = 999.0
    a = add_rolling(df, ["a"], [6, 10], "t")
    b = add_rolling(df2, ["a"], [6, 10], "t")
    pd.testing.assert_frame_equal(a.iloc[:12], b.iloc[:12])


def test_window_does_not_cross_segments():
    out = add_rolling(frame(), ["a"], [30], "t")
    assert out["a__mean30"].iloc[10] == 10.0    # first row of segment 1
    assert out["a__std30"].iloc[10] == 0.0
    assert out["a__delta30"].iloc[10] == 0.0