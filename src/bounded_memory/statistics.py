"""Seed-level confidence intervals used by the study and plotting tools."""

import math
from typing import Sequence

import numpy as np

# Two-sided 97.5% Student-t quantiles for 95% intervals across seeds.
_T975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    14: 2.145,
    19: 2.093,
    29: 2.045,
}


def t_interval(values: Sequence[float]):
    """Mean and 95% t-interval half-width across independent seeds."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return float(values.mean()), float("nan")
    df = n - 1
    quantile = _T975.get(df, _T975[max(k for k in _T975 if k <= df)] if df < 29 else 1.96)
    return float(values.mean()), float(quantile * values.std(ddof=1) / math.sqrt(n))
