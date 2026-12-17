"""engine.R: the count engine shared by simCounts() and the transcript simulator."""

import numpy as np
import pandas as pd

from . import _rbase as rb
from ._rbase import stop
from ._rstats import digamma, psigamma, rchisq, rgamma, rnorm, rpois, trigamma
from .pcr import _rhoForDuplication, pcrAmplify


def _trendFactor(mu, trend):
    if trend == "null": return mu * 0 + 1
    if trend == "inverse": return 1 + 1 / mu
    return rb.rpow(1 + 1 / rb.sqrt(mu), 2)


def _delta(par, n):
    if par.var == 0: return np.ones(n)
    if par.dist == "PTIII":
        s = _invchisqSkewness(par.var) if par.skewness is None else par.skewness
        if s == 0: return rb.exp(rb.sqrt(par.var) * rnorm(n))
        k = 4 / rb.rpow(s, 2)
        return rb.exp(np.sign(s) * rb.sqrt(par.var) * (rgamma(n, k) - k) / rb.sqrt(k))
    if par.dist == "lognormal": return rb.exp(rb.sqrt(par.var) * rnorm(n))
    d = 2 * _trigammaInverse(par.var)
    s = rb.exp(digamma(d / 2) - rb.log(d / 2))
    return s * d / rchisq(n, d)


def _invchisqSkewness(var):
    a = _trigammaInverse(var)
    return -psigamma(a, 2) / rb.rpow(trigamma(a), 1.5)


def _trigammaInverse(x):
    if x > 1e7: return 1 / rb.sqrt(x)
    if x < 1e-6: return 1 / x
    y = 0.5 + 1 / x
    for i in range(1, 51):
        tri = trigamma(y)
        dif = tri * (1 - tri / x) / psigamma(y, deriv=2)
        y = y + dif
        if -dif / y < 1e-8: break
    return y


def _groupExpand(x, group, n, what):
    if isinstance(x, dict): x = pd.Series(x)
    if rb.length(x) == 1: return np.repeat(np.asarray(x).reshape(-1), n)
    if group is None: raise stop("params$", what, " has one value per group, so group is needed")
    group = rb.droplevels(rb.asFactor(group))
    if len(group) != n: raise stop("group must have one label per sample")
    if rb.length(x) != len(group.categories): raise stop("params$", what, " must have one value per group level")
    if isinstance(x, pd.Series) and not isinstance(x.index, pd.RangeIndex):
        if set(map(str, x.index)) != set(group.categories): raise stop("names of params$", what, " must be the group levels")
        x = x.set_axis(list(map(str, x.index)))[list(group.categories)]
    return np.asarray(x).reshape(-1)[rb.asInteger(group) - 1]


def _pcrSamples(par, group, n):
    rate = np.full(n, np.nan) if par.duplication_rate is None else rb.dbl(_groupExpand(par.duplication_rate, group, n, "duplication.rate"))
    out = dict(cycles=_groupExpand(par.pcr_cycles, group, n, "pcr.cycles"), p=_groupExpand(par.pcr_efficiency, group, n, "pcr.efficiency"), rho=np.full(n, np.nan))
    for i in np.flatnonzero(~np.isnan(rate)): out["rho"][i] = _rhoForDuplication(rate[i], out["p"][i], out["cycles"][i])
    return out


def _simEngine(mu, par, kvec, meanvec=None, pcrvec=None):
    if meanvec is None: meanvec = np.asarray(par.mean).reshape(-1)[:1]
    G = mu.shape[0]
    n = mu.shape[1]
    if pcrvec is None: pcrvec = _pcrSamples(par, None, n)
    cyc = pcrvec["cycles"]
    pp = pcrvec["p"]
    rho = pcrvec["rho"]
    delta = _delta(par, G)
    phi = (_trendFactor(mu, par.trend) * delta.reshape(-1, 1)) * (kvec * rb.exp(rb.rep_len(meanvec, n)))
    phi = np.minimum(np.maximum(phi, 1e-8), 1e4)
    lam = rgamma(mu.size, shape=1 / phi, scale=mu * phi)
    lam[np.isnan(lam)] = 0
    lam = lam.reshape(G, n, order="F")
    rate = lam.copy()
    on = ~np.isnan(rho)
    if on.any():
        rate0 = lam[:, on] * rho[on]
        mol = rpois(rate0.size, rate0)
        amp = pcrAmplify(mol, np.repeat(pp[on], G), np.repeat(cyc[on], G)).reshape(G, int(on.sum()), order="F")
        tot = rb.colSums(amp)
        tot[tot == 0] = 1
        rate[:, on] = amp / tot * rb.colSums(mu[:, on])
    y = rpois(rate.size, rate)
    if np.any(y > 2147483647):
        raise stop("a simulated count exceeds the largest R integer (", 2147483647, "); use a smaller library.size")
    return dict(counts=y.astype(np.int32).reshape(G, n, order="F"), delta=delta, phi=phi)
