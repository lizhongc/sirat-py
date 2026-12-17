"""The helpers of the R package's tests/preamble.R, for the ported tests (tests/test_*.py)."""

import re
import warnings

import numpy as np
import pandas as pd
import pytest


def expectError(fun, pattern):
    """expectError(expr, pattern): fun() raises an error whose message contains pattern (fixed)"""
    with pytest.raises((ValueError, RuntimeError, OSError, TypeError, KeyError), match=re.escape(pattern)):
        fun()


def expectWarning(fun, pattern):
    """expectWarning(expr, pattern): fun() warns with a message containing pattern (fixed); returns
    fun()'s value"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        value = fun()
    seen = [str(x.message) for x in w]
    assert any(pattern in s for s in seen), f"expected a warning matching {pattern!r}, saw {seen}"
    return value


def _num(x):
    if isinstance(x, (pd.DataFrame, pd.Series)):
        x = x.to_numpy()
    return np.asarray(x, dtype=float).reshape(-1, order="F")


def allEqual(x, y, tol=1.5e-8):
    """isTRUE(all.equal(x, y, tolerance = tol, check.attributes = FALSE)) for numbers: the mean
    relative difference sum(|x - y|) / sum(|x|) over the values that differ, or the mean absolute
    difference if sum(|x|) is 0 or not finite"""
    a, b = _num(x), _num(y)
    if a.shape != b.shape:
        return False
    na, nb = np.isnan(a), np.isnan(b)
    if not np.array_equal(na, nb):
        return False
    a, b = a[~na], b[~nb]
    d = a != b
    if not d.any():
        return True
    xy = np.sum(np.abs(a[d] - b[d])) / d.sum()
    xn = np.sum(np.abs(a[d])) / d.sum()
    if np.isfinite(xn) and xn > tol:
        xy = xy / xn
    return bool(xy <= tol)


def near(x, y, tol):
    """near(x, y, tol) of preamble.R: isTRUE(all.equal(x, y, tolerance = tol, check.attributes = FALSE))"""
    return allEqual(x, y, tol)
