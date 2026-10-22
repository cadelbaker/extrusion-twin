import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrics import (DEFAULT_TAUS, block_bootstrap_ci, crps_normal, crps_quantiles,  # noqa: E402
                     evaluate_normal, evaluate_quantiles, interval_score, pit_histogram,
                     pit_normal, pit_quantiles, quantile_interval)

RNG = np.random.default_rng(0)


def test_crps_normal_matches_numerical_integral():
    y, mu, s = 0.7, 0.2, 1.3
    x = np.linspace(-20, 20, 400001)
    integral = np.sum((norm.cdf((x - mu) / s) - (x >= y)) ** 2) * (x[1] - x[0])
    assert abs(float(crps_normal(y, mu, s)) - integral) < 1e-3


def test_crps_quantiles_close_to_normal_crps():
    n = 3000
    y = RNG.normal(size=n)
    q = np.tile(norm.ppf(DEFAULT_TAUS), (n, 1))
    approx = crps_quantiles(y, q, DEFAULT_TAUS).mean()
    exact = crps_normal(y, 0.0, 1.0).mean()
    assert abs(approx - exact) < 0.02


def test_interval_score_known_values():
    s = interval_score(np.array([-1.0, 12.0, 5.0]), 0.0, 10.0, 0.9)
    assert np.allclose(s, [30.0, 50.0, 10.0])


def test_normal_and_quantile_coverage_are_calibrated():
    n = 50000
    mu, sigma = RNG.normal(size=n), np.full(n, 2.0)
    y = mu + sigma * RNG.normal(size=n)
    t = evaluate_normal(y, mu, sigma).iloc[0]
    q = mu[:, None] + sigma[:, None] * norm.ppf(DEFAULT_TAUS)[None, :]
    tq = evaluate_quantiles(y, q).iloc[0]
    for lv in (50, 80, 90, 95):
        assert abs(t[f"cov{lv}"] - lv / 100) < 0.01
        assert abs(tq[f"cov{lv}"] - lv / 100) < 0.01


def test_summary_has_one_row_per_regime():
    y = RNG.normal(size=100)
    reg = np.array(["steady"] * 60 + ["off"] * 40)
    t = evaluate_normal(y, np.zeros(100), np.ones(100), regimes=reg)
    assert list(t["group"]) == ["all", "steady", "off"]
    assert list(t["n"]) == [100, 60, 40]


def test_pit_is_uniform_when_calibrated():
    n = 100000
    mu = RNG.normal(size=n)
    y = mu + RNG.normal(size=n)
    h = pit_histogram(pit_normal(y, mu, 1.0))
    assert np.all(np.abs(h - 1.0) < 0.05)
    q = mu[:, None] + norm.ppf(DEFAULT_TAUS)[None, :]
    hq = pit_histogram(pit_quantiles(y, q, DEFAULT_TAUS))
    assert np.all(np.abs(hq - 1.0) < 0.15)


def test_block_bootstrap_interval():
    s = RNG.normal(size=2000)
    mean, lo, hi = block_bootstrap_ci(s, block=1, n_boot=1000)
    assert lo <= mean <= hi
    assert 0.06 < hi - lo < 0.12


def test_quantile_interval_needs_the_levels():
    q = np.zeros((3, 3))
    with pytest.raises(ValueError):
        quantile_interval(q, np.array([0.1, 0.5, 0.9]), 0.95)