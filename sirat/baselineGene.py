"""baselineGene.R: gene-level baselines (quantiles of Good-Turing proportions)."""

import numpy as np

from . import _rbase as rb
from ._rbase import stop
from ._rdata import RList, sysdata
from ._rstats import approx


def baselineQuantiles(counts, ngrid=20001):
    prop = _goodTuringProportions(np.asarray(counts, dtype=float))
    pooled = np.sort(prop.reshape(-1, order="F"))
    qgrid = np.linspace(0, 1, ngrid)
    return RList(qgrid=qgrid, qprop=approx(np.linspace(0, 1, pooled.size), pooled, xout=qgrid, rule=2), G=np.asarray(counts).shape[0])


def _goodTuringProportions(counts, conf=1.96):
    if np.any((counts < 0) | (counts != np.round(counts))): raise stop("counts must be non-negative integers")
    def col(x):
        r, n = np.unique(x[x > 0], return_counts=True)
        k = r.size
        prev = np.concatenate([[0.0], r[:-1]])
        logr = rb.log(r)
        logz = rb.log(2 * n / (np.concatenate([r[1:], [2 * r[k - 1] - prev[k - 1]]]) - prev))
        slope = rb.sum((logr - rb.mean(logr)) * (logz - rb.mean(logz))) / rb.sum(rb.rpow(logr - rb.mean(logr), 2))
        N = rb.sum(r * n)
        P0 = n[0] / N if r[0] == 1 else 0
        lgt = (r + 1) * rb.exp(slope * (rb.log(r + 1) - logr))
        nn = np.concatenate([n[1:], [0]])
        turing = (r + 1) * nn / n
        adjacent = np.concatenate([r[1:] == r[:-1] + 1, [False]])
        agree = np.abs(lgt - turing) <= conf * rb.sqrt(rb.rpow(r + 1, 2) * nn / rb.rpow(n, 2) * (1 + nn / n))
        s = int(np.flatnonzero(~adjacent | agree)[0]) + 1
        rstar = np.concatenate([turing[:s - 1], lgt[s - 1:]])
        p = (1 - P0) * rstar / rb.sum(n * rstar)
        out = np.full(x.size, np.nan)
        m = rb.match(x, r)
        out[m > 0] = p[m[m > 0] - 1]
        out[x == 0] = P0 / np.sum(x == 0)
        return out
    return np.column_stack([col(counts[:, j]) for j in range(counts.shape[1])])


def _baselineProps(G, baseline):
    if baseline is None: baseline = "basal"
    if isinstance(baseline, str): baseline = sysdata()[{"H1975": "h1975Baseline", "basal": "basalBaseline", "kidney": "kidneyBaseline", "soleus": "soleusBaseline"}[rb.matchArg(baseline, ["H1975", "basal", "kidney", "soleus"])]]
    if G is None: G = rb.length(baseline) if rb.isNumeric(baseline) else baseline.get("G")
    if G is None: raise stop("ngenes must be given for a baseline without a number of reference genes")
    if rb.isNumeric(baseline):
        baseline = np.asarray(baseline, dtype=float).reshape(-1)
        if baseline.size != G: raise stop("a numeric baseline must have length ngenes")
        if np.any(~np.isfinite(baseline)) or np.any(baseline < 0) or rb.sum(baseline) <= 0: raise stop("baseline proportions must be non-negative")
        return baseline / rb.sum(baseline)
    p = approx(baseline["qgrid"], baseline["qprop"], xout=np.arange(1, G + 1) / (G + 1))
    return p / rb.sum(p)
