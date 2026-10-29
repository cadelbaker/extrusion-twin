import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alert_eval import alarms_at_recall, avg_precision, cdf_at, p_oos  # noqa: E402
from metrics import DEFAULT_TAUS  # noqa: E402
from regime_labels import label_regimes  # noqa: E402

TAUS = np.asarray(DEFAULT_TAUS, float)
RCFG = {"data": {"time_col": "t", "target": "y"},
        "regimes": {"off_threshold": 0.0, "startup_minutes": 4, "recipe_change_minutes": 4,
                    "recipe_cols": ["sp"], "recipe_tol": 0.5}}


def regime_frame(y=None):
    y = [0, 0, 5, 5, 5, 5, 5, 5, 5, 5, np.nan, 0, 5, 5, 5] if y is None else y
    n = len(y)
    return pd.DataFrame({
        "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(2 * np.arange(n), unit="m"),
        "segment": [0] * 13 + [1] * 2,
        "y": y,
        "sp": [1] * 6 + [2] * 7 + [1, 1]})


def test_regime_rules():
    got = list(label_regimes(regime_frame(), RCFG))
    assert got == ["off", "off", "startup", "startup", "startup",   # window is inclusive (0, 2, 4 min)
                   "steady", "recipe_change", "recipe_change", "recipe_change",
                   "steady", "missing", "off", "startup",
                   "steady", "steady"]                              # new segment: no carry-over


def test_regime_labels_use_only_the_past():
    base = list(label_regimes(regime_frame(), RCFG))
    y2 = [0, 0, 5, 5, 5, 5, 5, 5, 5, 99, 0, 0, 0, 0, 0]
    changed = list(label_regimes(regime_frame(y2), RCFG))
    assert base[:9] == changed[:9]


def normal_Q(mu, sigma, n=1):
    return np.tile(mu + sigma * norm.ppf(TAUS), (n, 1))


def test_cdf_hits_levels_is_monotone_and_has_sane_tails():
    Q = normal_Q(10.0, 1.0)[0]
    F = cdf_at(np.tile(Q, (len(Q), 1)), TAUS, Q)
    assert np.allclose(F, TAUS, atol=1e-9)
    xs = np.linspace(5, 15, 400)
    F = cdf_at(np.tile(Q, (len(xs), 1)), TAUS, xs)
    assert (np.diff(F) >= -1e-12).all() and F.min() >= 0 and F.max() <= 1
    assert F[0] < 1e-3 and F[-1] > 1 - 1e-3


def test_cdf_matches_the_normal_cdf_inside_the_grid():
    Q = normal_Q(10.0, 1.0)[0]
    xs = np.linspace(Q[0], Q[-1], 300)
    F = cdf_at(np.tile(Q, (len(xs), 1)), TAUS, xs)
    assert np.abs(F - norm.cdf(xs - 10.0)).max() < 0.01


def test_p_oos_known_values():
    Q = normal_Q(10.0, 1.0)
    p = p_oos(Q, TAUS, np.array([9.0]), np.array([11.0]))[0]
    assert abs(p - 2 * (1 - norm.cdf(1.0))) < 0.01          # 0.3173
    assert p_oos(Q, TAUS, np.array([0.0]), np.array([20.0]))[0] < 1e-3
    assert p_oos(Q, TAUS, np.array([6.0]), np.array([7.0]))[0] > 0.99   # spec far below forecast
    point = np.full((1, len(TAUS)), 10.0)
    assert p_oos(point, TAUS, np.array([9.0]), np.array([11.0]))[0] < 1e-6


def test_avg_precision_known_values_and_matches_sklearn():
    assert avg_precision(np.array([.9, .8, .2, .1]), np.array([True, True, False, False])) == 1.0
    ap = avg_precision(np.array([.9, .8, .7, .6]), np.array([True, False, True, False]))
    assert abs(ap - (1 + 2 / 3) / 2) < 1e-12
    rng = np.random.default_rng(5)
    s, e = rng.random(5000), rng.random(5000) < 0.1
    assert abs(avg_precision(s, e) - average_precision_score(e, s)) < 1e-9


def test_alarms_at_recall():
    s = np.array([.9, .8, .7, .6, .5, .4])
    e = np.array([True, False, True, False, True, False])
    fp, prec, thr = alarms_at_recall(s, e, 0.8)
    assert (fp, round(prec, 6), thr) == (2, 0.6, 0.5)
    fp, prec, thr = alarms_at_recall(s, e, 0.5)
    assert fp == 1 and abs(prec - 2 / 3) < 1e-12 and abs(thr - 0.7) < 1e-12
    assert np.isnan(alarms_at_recall(s, np.zeros(6, bool))[0])