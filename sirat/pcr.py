"""pcr.R: PCR amplification as a Galton-Watson process."""

import numpy as np
import pandas as pd

from . import _rbase as rb
from ._roptim import uniroot
from ._rstats import rbinom, rnorm


def pcrAmplify(x, p, cycles):
    x = np.array(x, dtype=float).reshape(-1)
    p = rb.rep_len(np.asarray(p, dtype=float), x.size)
    cycles = rb.rep_len(np.asarray(cycles, dtype=float), x.size)
    for t in range(1, int(max(cycles.max() if cycles.size else 0, 0)) + 1):
        on = cycles >= t
        small = on & (x < 1e7)
        big = on & ~small
        inc = np.zeros(x.size)
        inc[small] = rbinom(int(small.sum()), x[small], p[small])
        if big.any(): inc[big] = np.maximum(0, rnorm(int(big.sum()), x[big] * p[big], rb.sqrt(x[big] * p[big] * (1 - p[big]))))
        x = x + inc
    return x


def pcrMoments(p, cycles):
    n = max(rb.length(p), rb.length(cycles))
    p = rb.rep_len(np.asarray(p, dtype=float), n)
    cycles = rb.rep_len(np.asarray(cycles, dtype=float), n)
    m = 1 + p
    s2 = p * (1 - p)
    v = np.where(cycles == 0, 0, s2 * rb.rpow(m, cycles - 1) * (rb.rpow(m, cycles) - 1) / (m - 1))
    out = pd.DataFrame({"mean": rb.rpow(m, cycles), "var": v, "kappa": (1 - p) / (1 + p) * (1 - rb.rpow(m, -cycles))})
    return out.iloc[0] if n == 1 else out


def _duplicationRate(rho, p, cycles):
    q = -rb.expm1(-1 / (rho * rb.rpow(1 + p, cycles)))
    for t in range(1, int(cycles) + 1): q = q * (1 + p - p * q)
    return 1 - rho * q


def _rhoForDuplication(rate, p, cycles):
    def f(l): return _duplicationRate(rb.exp(l), p, cycles) - rate
    return rb.exp(uniroot(f, [-40, 40], tol=1e-12)["root"])
