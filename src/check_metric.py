"""Hand-checks of src/metrics.py against known values. Run: .venv\Scripts\python.exe src\check_metric.py"""
import numpy as np
from scipy.stats import norm

from metrics import (DEFAULT_TAUS, crps_normal, crps_quantiles, interval_score,
                     mae, quantile_interval, rmse)

T = np.asarray(DEFAULT_TAUS, float)
fails = 0


def check(name, got, want, tol=1e-4):
    global fails
    ok = abs(got - want) <= tol
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: got {got:.4f}, want {want:.4f}")


# Grid CRPS (tails below 0.025 and above 0.975 are ignored, so it reads slightly low)
for name, qf, y, want in [
    ("point mass at 1, y=3", lambda t: np.ones_like(t), 3.0, 1.9000),
    ("Uniform(0,1), y=0.5", lambda t: t, 0.5, 0.0820),
    ("N(0,1), y=0", norm.ppf, 0.0, 0.2289),
    ("N(0,1), y=1", norm.ppf, 1.0, 0.5984),
]:
    got = crps_quantiles(np.array([y]), qf(T)[None, :], T)[0]
    check("grid CRPS " + name, got, want)

# Closed-form Normal CRPS
check("crps_normal N(0,1), y=0", crps_normal([0.0], [0.0], [1.0])[0], 2 * norm.pdf(0) - 1 / np.sqrt(np.pi))
check("crps_normal N(0,1), y=1", crps_normal([1.0], [0.0], [1.0])[0], 0.6024, 1e-4)

# Unsorted quantiles must be sorted inside (no crossing)
q = norm.ppf(T)[None, :]
a = crps_quantiles(np.array([0.5]), q, T)[0]
b = crps_quantiles(np.array([0.5]), q[:, ::-1], T)[0]
check("unsorted quantiles give the same CRPS", b, a, 1e-12)

# Winkler / interval score by hand: width 2 + 2/0.05 * 3 = 122
check("interval_score miss above", interval_score([5.0], [0.0], [2.0], 0.95)[0], 122.0, 1e-9)
check("interval_score inside", interval_score([1.0], [0.0], [2.0], 0.95)[0], 2.0, 1e-9)

# Point metrics by hand
check("rmse", rmse([1, 2, 3], [2, 2, 5]), np.sqrt(5 / 3), 1e-9)
check("mae", mae([1, 2, 3], [2, 2, 5]), 1.0, 1e-9)

# 95% interval picks the 0.025 and 0.975 quantiles
lo, hi = quantile_interval(norm.ppf(T)[None, :], T, 0.95)
check("95% lower = z(0.025)", lo[0], norm.ppf(0.025), 1e-9)
check("95% upper = z(0.975)", hi[0], norm.ppf(0.975), 1e-9)

print("\nALL CHECKS PASSED" if fails == 0 else f"\n{fails} CHECK(S) FAILED")