"""R's random number and distribution functions for the line-by-line port.

set_seed(k) followed by these functions gives the numbers R gives after set.seed(k) (R 4.6.1,
default RNGkind: Mersenne-Twister, Inversion, Rejection). The argument handling follows the R
functions of the stats package (rgamma's rate/scale, rexp's 1/rate, recycling of parameters); the
draws come from sirat._core (R's RNG.c and nmath). Results are 1-D NumPy arrays; integer results
(rpois, rbinom, sample) are int32 unless R would switch to double.
"""

import warnings

import numpy as np

from . import _core


def set_seed(seed):
    """set.seed(seed)"""
    _core.set_seed(int(seed))


def _n(n):
    v = np.asarray(n).reshape(-1)
    if v.size == 1:
        d = float(v[0])
        if np.isnan(d) or d < 0:
            raise ValueError("invalid arguments")
        return int(d)
    return v.size


def _vec(x):
    return np.asarray(x, dtype=float).reshape(-1, order="F")


def _rand(name, n, *par):
    x, naflag, msgs = _core.r_random(name, _n(n), *[_vec(p) for p in par])
    for m in msgs:
        warnings.warn(m, RuntimeWarning, stacklevel=3)
    if naflag:
        warnings.warn("NAs produced", RuntimeWarning, stacklevel=3)
    return x


def runif(n, min=0.0, max=1.0):
    return _rand("runif", n, min, max)


def rnorm(n, mean=0.0, sd=1.0):
    return _rand("rnorm", n, mean, sd)


def rgamma(n, shape, rate=None, scale=None):
    if rate is not None and scale is not None:
        if np.all(np.abs(_vec(rate) * _vec(scale) - 1) < 1e-15):
            warnings.warn("specify 'rate' or 'scale' but not both", stacklevel=2)
        else:
            raise ValueError("specify 'rate' or 'scale' but not both")
    if scale is None:
        scale = 1 / _vec(1.0 if rate is None else rate)
    return _rand("rgamma", n, shape, scale)


def rpois(n, lambda_):
    return _rand("rpois", n, lambda_)


def rbinom(n, size, prob):
    return _rand("rbinom", n, size, prob)


def rchisq(n, df):
    return _rand("rchisq", n, df)


def rexp(n, rate=1.0):
    return _rand("rexp", n, 1 / _vec(rate))


def sample_int(n, size=None, replace=False, prob=None):
    """sample.int(n, size, replace, prob): 1-based indices"""
    if size is None:
        size = n
    if prob is not None:
        return _core.r_sample_prob(int(n), int(size), bool(replace), np.asarray(prob, dtype=float).reshape(-1))
    if n > 1e7 and not replace and size <= n / 2:
        raise NotImplementedError("sample.int with useHash = TRUE (n > 1e7) is not ported")
    return _core.r_sample(float(n), int(size), bool(replace))


def sample(x, size=None, replace=False, prob=None):
    """sample(x, size, replace, prob): a number x >= 1 means 1:x (values returned 1-based, as in
    R); otherwise the elements of x."""
    if np.ndim(x) == 0 and isinstance(x, (int, float, np.integer, np.floating)) and np.isfinite(x) and x >= 1:
        return sample_int(x, size, replace, prob)
    xs = np.asarray(x)
    xs = xs.reshape(-1, order="F")
    i = sample_int(xs.size, xs.size if size is None else size, replace, prob)
    return xs[np.asarray(i, dtype=np.int64) - 1]


def approx(x, y, xout, rule=1, ties="mean"):
    """approx(x, y, xout, rule)$y: linear interpolation as R's approx1 (stats/src/approx.c), after
    regularize.values (NA pairs removed, sorted by x, tied x collapsed to the mean of y)"""
    from . import _rbase as rb
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if np.any(np.diff(x) < 0):
        o = np.argsort(x, kind="stable")
        x, y = x[o], y[o]
    ux = np.unique(x)
    if ux.size < x.size:
        warnings.warn("collapsing to unique 'x' values", stacklevel=2)
        y = np.array([rb.mean(y[x == u]) for u in ux])
        x = ux
    if x.size <= 1:
        raise ValueError("need at least two non-NA values to interpolate")
    rule = np.resize(np.asarray(rule).reshape(-1), 2)
    ylow = np.nan if rule[0] == 1 else y[0]
    yhigh = np.nan if rule[1] == 1 else y[-1]
    v = np.asarray(xout, dtype=float).reshape(-1)
    n = x.size
    i = np.clip(np.searchsorted(x, v, side="right") - 1, 0, n - 2)
    j = i + 1
    with np.errstate(invalid="ignore"):
        out = y[i] + (y[j] - y[i]) * ((v - x[i]) / (x[j] - x[i]))
    out = np.where(v == x[i], y[i], out)
    out = np.where(v == x[j], y[j], out)
    out = np.where(v < x[0], ylow, np.where(v > x[-1], yhigh, out))
    return np.where(np.isnan(v), v, out)


def _math(name, args, flags=()):
    vals = tuple(_vec(a) for a in args)
    y, nanflag, msgs = _core.r_math(name, vals, tuple(bool(f) for f in flags))
    for m in msgs:
        warnings.warn(m, RuntimeWarning, stacklevel=3)
    if nanflag:
        warnings.warn("NaNs produced", RuntimeWarning, stacklevel=3)
    x = np.asarray(args[0])
    if x.ndim > 1 and y.size == x.size:
        y = y.reshape(x.shape, order="F")
    elif all(np.ndim(a) == 0 for a in args):
        y = float(y[0])
    return y


def dnorm(x, mean=0.0, sd=1.0, log=False):
    return _math("dnorm", (x, mean, sd), (log,))


def dlnorm(x, meanlog=0.0, sdlog=1.0, log=False):
    return _math("dlnorm", (x, meanlog, sdlog), (log,))


def pnorm(q, mean=0.0, sd=1.0, lower_tail=True, log_p=False):
    return _math("pnorm", (q, mean, sd), (lower_tail, log_p))


def qnorm(p, mean=0.0, sd=1.0, lower_tail=True, log_p=False):
    return _math("qnorm", (p, mean, sd), (lower_tail, log_p))


def plogis(q, location=0.0, scale=1.0, lower_tail=True, log_p=False):
    return _math("plogis", (q, location, scale), (lower_tail, log_p))


def dgamma(x, shape, rate=1.0, scale=None, log=False):
    if scale is None:
        scale = 1 / np.asarray(rate, dtype=float)
    return _math("dgamma", (x, shape, scale), (log,))


def dpois(x, lambda_, log=False):
    return _math("dpois", (x, lambda_), (log,))


def digamma(x):
    return _math("digamma", (x,))


def trigamma(x):
    return _math("trigamma", (x,))


def lgamma(x):
    return _math("lgamma", (x,))


def psigamma(x, deriv=0):
    return _math("psigamma", (x, deriv))


def quantile(x, probs):
    """quantile(x, probs, names = FALSE) of type 7 (x without NA)"""
    x = np.sort(np.asarray(x, dtype=float).reshape(-1))
    probs = np.asarray(probs, dtype=float).reshape(-1)
    n = x.size
    index = 1 + max(n - 1, 0) * probs
    lo = np.floor(index).astype(np.int64)
    hi = np.ceil(index).astype(np.int64)
    qs = x[lo - 1]
    i = np.flatnonzero((index > lo) & (x[hi - 1] != qs))
    h = (index - lo)[i]
    qs[i] = (1 - h) * qs[i] + h * x[hi[i] - 1]
    return qs
