"""fraglen.R: fragment-length distributions and library complexity."""

import warnings

import numpy as np

from . import _core
from . import _rbase as rb
from ._rbase import stop
from ._roptim import optim, uniroot
from ._rstats import dgamma, dlnorm

_fragmentPresets = {"short": dict(mean=180, sd=70, max=500), "medium": dict(mean=250, sd=85, max=1000), "long": dict(mean=300, sd=105, max=1000)}


def _fragWeights(family, mu, sd, m, M):
    f = np.arange(m, M + 1, dtype=float)
    if family == "gamma":
        w = dgamma(f, shape=rb.rpow(mu / sd, 2), scale=rb.rpow(sd, 2) / mu, log=True)
    else:
        s2 = rb.log(1 + rb.rpow(sd / mu, 2))
        w = dlnorm(f, meanlog=rb.log(mu) - s2 / 2, sdlog=rb.sqrt(s2), log=True)
    w = rb.exp(w - np.max(w))
    return w / rb.sum(w)


def _truncMoments(family, mu, sd, m, M):
    f = np.arange(m, M + 1, dtype=float)
    w = _fragWeights(family, mu, sd, m, M)
    mm = rb.sum(f * w)
    return np.array([mm, rb.sqrt(rb.sum(rb.rpow(f - mm, 2) * w))])


def _realisedParams(family, mean, sd, m, M):
    if mean <= m or mean >= M: raise stop("The realised fragment.length.mean must lie strictly between fragment.length.min and fragment.length.max.")

    def obj(p):
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            got = _truncMoments(family, rb.exp(p[0]), rb.exp(p[1]), m, M)
        if np.any(~np.isfinite(got)): return np.inf
        return rb.sum(rb.rpow(got / np.array([mean, sd]) - 1, 2))
    o = optim(np.array([rb.log(mean), rb.log(sd)]), obj, control=dict(reltol=1e-14, maxit=5000))
    got = _truncMoments(family, rb.exp(o["par"][0]), rb.exp(o["par"][1]), m, M)
    if np.max(np.abs(got / np.array([mean, sd]) - 1)) > 1e-4: raise stop("No %s distribution truncated to [%d, %d] has realised mean %g and sd %g; the closest is mean %.1f and sd %.1f." % ("gamma" if family == "gamma" else "log-normal", m, M, mean, sd, got[0], got[1]))
    return np.array([rb.exp(o["par"][0]), rb.exp(o["par"][1])])


def _complexityForDuplication(rate, N, cycles, eta, eta_a, eta_b):
    X = np.asarray(_core.C_pcrCopies(int(cycles), float(eta), float(eta_a), float(eta_b), np.array([20261006.0, 1.0]), 20000), dtype=float)
    mx = rb.mean(X)

    def duprate(C): return 1 - C * rb.mean(1 - rb.exp(-N * X / (C * mx))) / N
    if rate >= duprate(1): raise stop("duplication.rate must be below %.4f for library.size = %d." % (duprate(1), N))
    def f(lc): return duprate(rb.exp(lc)) - rate
    hi = rb.log(N) + 20
    if f(hi) > 0: raise stop("duplication.rate is too small to reach; give a larger rate or leave it out (every read pair its own molecule).")
    C = rb.exp(uniroot(f, [0, hi], tol=1e-10)["root"])
    if np.round(C) > 2147483647: raise stop("duplication.rate = %g with library.size = %d needs %.3g library molecules, more than the 2147483647 supported; give a larger duplication.rate." % (rate, N, C))
    return C
