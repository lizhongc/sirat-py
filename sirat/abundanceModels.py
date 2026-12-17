"""abundanceModels.R: two abundance models (LN2, Zipf) fitted to counts, and draws from them."""

import numpy as np

from . import _core
from . import _rbase as rb
from ._rdata import RList
from ._roptim import optim
from ._rstats import dnorm, dpois, plogis, pnorm, rexp, rgamma, rnorm, runif, sample_int


def _ln2_dens(y, th):
    w = plogis(th[0])
    return w * dnorm(y, th[1], rb.exp(th[2])) + (1 - w) * dnorm(y, th[3], rb.exp(th[4]))


def _zipf_dens(y, th):
    a = rb.exp(th[1])
    with np.errstate(over="ignore", invalid="ignore"):
        return np.where(np.asarray(y) >= th[0], a * rb.exp(-a * (np.asarray(y) - th[0])), 0)


_abDens = dict(LN2=_ln2_dens, Zipf=_zipf_dens)


def _ln2_cdf(y, th):
    w = plogis(th[0])
    return w * pnorm(y, th[1], rb.exp(th[2])) + (1 - w) * pnorm(y, th[3], rb.exp(th[4]))


def _zipf_cdf(y, th):
    return np.where(np.asarray(y) >= th[0], 1 - rb.exp(-rb.exp(th[1]) * (np.asarray(y) - th[0])), 0)


_abCDF = dict(LN2=_ln2_cdf, Zipf=_zipf_cdf)

_abStart = dict(LN2=[[0.5, -4, rb.log(2), 7, rb.log(2)], [1, -2, rb.log(3), 6.5, rb.log(1.5)], [0, -6, rb.log(1), 7.5, rb.log(2.5)]], Zipf=[[-5, rb.log(0.3)], [-2, rb.log(0.15)]])

_abEnv = RList()
_abK1 = 1000


def _abGrid():
    if _abEnv.get("W") is None:
        grid = rb.seqBy(-25, 7.6, 0.005)
        k = np.arange(_abK1 + 1)
        W = dpois(np.tile(k, grid.size), np.repeat(rb.exp(grid), k.size)).reshape(k.size, grid.size, order="F")
        W = W * (np.concatenate([[0.5], np.ones(grid.size - 2), [0.5]]) * 0.005)
        big = W > 1e-15 * W.max(axis=1, keepdims=True)
        first = np.argmax(big, axis=1) + 1
        last = grid.size - np.argmax(big[:, ::-1], axis=1)
        _abEnv.start = (first - 1).astype(np.int32)
        _abEnv.len = (last - first + 1).astype(np.int32)
        _abEnv.w = np.concatenate([W[i, first[i] - 1:last[i]] for i in range(W.shape[0])])
        _abEnv.grid = grid
        _abEnv.W = W
    return _abEnv


def _abPMF(m, th):
    q = _abGrid()
    p = _core.C_bandSum(_abDens[m](q.grid, th), q.start, q.len, q.w)
    p[0] = p[0] + _abCDF[m](q.grid[0], th)
    return dict(low=p, high=lambda k: _abCDF[m](rb.log(k + 0.5), th) - _abCDF[m](rb.log(k - 0.5), th))


def _abNLL(th, m, k, n):
    p = _abPMF(m, th)
    lo = k <= _abK1
    pk = np.concatenate([p["low"][k[lo].astype(np.int64)], p["high"](k[~lo])])
    return -rb.sum(n * rb.log(np.maximum(pk, 1e-300)))


def _abFit(m, x):
    k, n = np.unique(np.asarray(x, dtype=float), return_counts=True)
    n = n.astype(float)
    best = None
    for st in _abStart[m]:
        f = optim(st, _abNLL, m=m, k=k, n=n, control=dict(maxit=4000))
        f = optim(f["par"], _abNLL, m=m, k=k, n=n, method="BFGS", control=dict(maxit=1000))
        if best is None or f["value"] < best["value"]: best = f
    return RList(model=m, par=best["par"], logLik=-best["value"], N=rb.sum(x))


def _abPost(fit, x):
    x = np.asarray(x)
    q = _abGrid()
    g = _abDens[fit.model](q.grid, fit.par)
    lam = np.zeros(x.size)
    for k in rb.unique(x[x <= _abK1]):
        i = np.flatnonzero(x == k)
        w = q.W[int(k), :] * g
        if k == 0: w[0] = w[0] + _abCDF[fit.model](q.grid[0], fit.par)
        j = sample_int(q.grid.size, i.size, replace=True, prob=w)
        lam[i] = rb.exp(q.grid[j - 1] + runif(i.size, -0.0025, 0.0025))
    i = np.flatnonzero(x > _abK1)
    lam[i] = rgamma(i.size, shape=x[i], rate=1)
    return lam


def _abDraw(fit, n):
    th = fit.par
    if fit.model == "LN2":
        test = runif(n) < plogis(th[0])
        ans = np.zeros(test.size)
        if test.any(): ans[test] = rnorm(n, th[1], rb.exp(th[2]))[test]
        if (~test).any(): ans[~test] = rnorm(n, th[3], rb.exp(th[4]))[~test]
        return ans
    return th[0] + rexp(n, rb.exp(th[1]))


def _abShift(fit):
    th = np.array(fit.par, dtype=float)
    if fit.model == "LN2" and th[1] > th[3]: th = np.array([-th[0], th[3], th[4], th[1], th[2]])
    loc = [1, 3] if fit.model == "LN2" else [0]
    th[loc] = th[loc] - rb.log(fit.N)
    fit = fit.copy()
    fit.par = th
    fit.N = 1
    return fit
