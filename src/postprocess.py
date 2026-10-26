"""Shared post-processing for forecast quantiles."""
import numpy as np


def clip_nonneg(Q):
    """Film thickness cannot be negative: raise any quantile below 0 to 0."""
    return np.maximum(np.asarray(Q, float), 0.0)