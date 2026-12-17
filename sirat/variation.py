"""variation.R: dispersions and gamma draws of expression (transcript level)."""

import numpy as np

from . import _rbase as rb
from ._rstats import rgamma
from .engine import _delta, _groupExpand, _trendFactor


def _perMillion(x):
    return 1e6 * (x / rb.colSums(x))


def _dispersion(M, efflen, library_size, group, gene, par):
    if par.unit == "gene":
        u = rb.unique(gene)
        delta = _delta(par, len(u))[rb.match(gene, u) - 1]
    else:
        delta = _delta(par, M.shape[0])
    tf = 1
    if par.trend != "null":
        if efflen is None:
            raise rb.stop("a dispersion trend needs the EffectiveLength column of the baseline")
        w = M * np.asarray(efflen, dtype=float).reshape(-1, 1)
        mu = w / rb.colSums(w) * np.asarray(library_size, dtype=float)
        tf = _trendFactor(mu, par.trend)
    kvec = np.ones(rb.length(group))
    if par.noisy is not None:
        kvec[np.asarray(par.noisy, dtype=np.int64).reshape(-1) - 1] = par.k
    phi = (tf * np.broadcast_to(delta.reshape(-1, 1), M.shape)) * (kvec * rb.exp(_groupExpand(par.mean, group, M.shape[1], "mean")))
    return np.minimum(np.maximum(phi, 1e-8), 1e4)


def _drawTPM(M, phi):
    expr = rgamma(M.size, shape=1 / phi, scale=M * phi)
    expr[np.isnan(expr)] = 0
    return _perMillion(expr.reshape(M.shape, order="F"))
