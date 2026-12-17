"""simAbundance.R: relative abundances per sample with group (DE) and batch effects."""

import numpy as np
import pandas as pd

from . import _rbase as rb
from ._rbase import stop
from ._rdata import RList, rclass
from ._rstats import rnorm, runif, sample
from .baselineGene import _baselineProps


@rclass("simAbundance")
class SimAbundance(RList):
    """the result of simAbundance() (R class "simAbundance")"""


def makeLFC(G, nlevels, prop=0.1, lfc=2, dist="null"):
    if not isinstance(dist, str) or dist not in ("null", "uniform", "normal"):
        raise stop("dist must be one of \"null\", \"uniform\" or \"normal\": one family for every level")
    if not rb.isNumeric(prop) or rb.isNA(prop).any() or np.any((rb.dbl(prop) < 0) | (rb.dbl(prop) > 1)): raise stop("prop must be in [0, 1]")
    if not rb.isNumeric(lfc) or np.any(~np.isfinite(rb.dbl(lfc))) or np.any(rb.dbl(lfc) <= 0): raise stop("lfc must be positive numbers")
    nl = max(nlevels - 1, 0)
    for x in (prop, lfc):
        if rb.length(x) != 1 and rb.length(x) != nl: raise stop("prop and lfc must have one value, or one per level after the first (", nl, ")")
    out = np.zeros((G, nlevels))
    if nlevels > 1:
        prop = rb.rep_len(rb.dbl(prop), nl)
        lfc = rb.rep_len(rb.dbl(lfc), nl)
        for l in range(2, nlevels + 1):
            i = sample(G, round(prop[l - 2] * G))
            out[i - 1, l - 1] = _drawLFC(i.size, lfc[l - 2], dist)
    return out


def _drawLFC(n, lfc, dist):
    if dist == "null": return sample([-lfc, lfc], n, replace=True)
    if dist == "uniform": return runif(n, -lfc, lfc)
    return rnorm(n, 0, lfc)


def _effectMatrix(G, f, spec, name, what):
    L = len(f.categories)
    if isinstance(spec, (np.ndarray, pd.DataFrame)) and np.ndim(spec) == 2:
        if np.shape(spec) != (G, L): raise stop(name, " matrix must be ngenes x nlevels(", what, ")")
        return np.asarray(spec, dtype=float)
    spec = dict(spec)
    for field in [k for k in spec if k in ("prop", "lfc")]:
        x = spec[field]
        if isinstance(x, dict): x = pd.Series(x)
        if rb.length(x) > 1 and isinstance(x, pd.Series) and not isinstance(x.index, pd.RangeIndex):
            if set(map(str, x.index)) != set(rb.levels(f)[1:]): raise stop(name, "$", field, " names must be the ", what, " levels after the first: ", ", ".join(rb.levels(f)[1:]))
            spec[field] = x.set_axis(list(map(str, x.index)))[rb.levels(f)[1:]].to_numpy()
    return makeLFC(G, L, **spec)


def simAbundance(group, ngenes=None, baseline=None, de=dict(prop=0.1, lfc=2, dist="null"), batch=None, be=dict(prop=0.2, lfc=1, dist="normal"), effects=None):
    r"""Abundance Matrix for a Group Design with Batch Effects.

    Builds the matrix of expected proportions a_{gi} \propto p_g 2^{beta_{g,c(i)} + gamma_{g,b(i)}},
    with every column rescaled to sum to 1, from Good-Turing baseline proportions p_g, log2 fold
    changes beta drawn relative to the first group and, if batch is given, log2 batch effects gamma
    drawn relative to the first batch, both centred over the levels by default (effects). Group and
    batch effects add on the log2 scale, so the fold changes between groups are the same in every
    batch. The result is the main input of simCounts.

    Parameters
    ----------
    group
        factor or vector of group labels, one per sample; unused factor levels are dropped (also for
        batch).
    ngenes
        number of genes G; None (default) uses the number of reference genes of baseline (34794 for
        H1975, 34544 for basal, 19785 for kidney, 34154 for soleus, the G element of a quantile
        list). Expected counts are p_g N_i with sum_g p_g = 1, so a smaller ngenes than the
        reference raises every gene's expected count by about the ratio of the two and gives fewer
        zeros than the reference data.
    baseline
        None or "basal" (default: built-in Good-Turing quantiles of three sorted mouse mammary
        basal-cell libraries of GSE227748, salmon against GENCODE vM39 summarized to genes, all
        34544 genes with a non-zero count), "H1975" (three H1975 lung adenocarcinoma cell-line
        libraries of GSE172421, salmon against GENCODE v50 summarized to genes, all 34794 genes with
        a non-zero count), "kidney" (70 TCGA kidney normal samples of the SimSeq package, all 19785
        genes with a non-zero count), "soleus" (eight soleus libraries of GSE338580 from 28-month-
        old male C57BL/6 control mice, one per animal, salmon against GENCODE vM39 summarized to
        genes, all 34154 genes with a non-zero count; a muscle profile in which the 100 most
        abundant genes, many of them mitochondrial, take about half of the reads), list(qgrid,
        qprop, G): the quantile function of pooled Good-Turing proportions of reference libraries,
        qprop at probabilities qgrid in [0, 1], with G the number of reference genes; or numeric
        proportions of length G.
    de
        list(prop, lfc, dist), or a G x nlevels(group) matrix of log2 fold changes. Each group after
        the first is compared with the first: round(prop * G) genes, chosen at random and
        independently for each group, get a log2 fold change drawn by dist: "null", +lfc or -lfc
        with equal probability; "uniform", uniform on (-lfc, lfc); "normal", normal with mean 0 and
        standard deviation lfc (lfc positive); prop and lfc may each have one value per group after
        the first, named by group level (in any order) or in level order, while dist is one family
        used for every group, e.g. de = list(prop = c(B = 0.1, C = 0.05), lfc = c(B = 1, C = 2)).
    batch
        factor or vector of batch labels, one per sample, or None for no batch effect. It may be
        balanced with, partly confounded with or identical to group.
    effects
        "centred" (default): each gene's effects are centred on the midpoint of their range across
        levels, (max + min)/2 (for two groups -beta/2 and +beta/2; for a gene DE in one of three
        groups -beta/2, +beta/2, -beta/2), so up- and down-regulated genes have the same average
        abundance and the composition effect is near zero. "reference": the first group (and batch)
        is at the baseline and the effects are put on the other levels, as in the published voom
        design, so an up-regulated gene has a higher average abundance than a down-regulated one;
        with sparse counts this makes filterByExpr keep mostly up-regulated DE genes. Contrasts
        between levels are the same under both; a user matrix in de or be is centred too under
        "centred". The stored lfc and blfc are the effects as applied.
    be
        batch effects: list(prop, lfc, dist) drawn as for de with each batch after the first
        compared with the first, or a G x nlevels(batch) matrix of log2 effects; as for de, the list
        values may be given per batch after the first. The default shifts 20% of the genes by N(0,
        1) per batch.

    Returns
    -------
    A list of class "simAbundance": abundance (G x n, columns sum to 1), group, lfc (G x groups),
    batch and blfc (G x batches; both None without batch), baseline, lfcVsFirst (G x (groups - 1):
    the log2 fold change of each later group against the first, as drawn, so not affected by
    centring), deVsFirst (lfcVsFirst != 0, the truth for each comparison with the first group) and
    size, the normalizing totals S_i = sum_g p_g 2^{beta_{g,c(i)} + gamma_{g,b(i)}} used by
    simCounts(composition = "fixnull").

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    effects = rb.matchArg(effects, ["centred", "reference"])
    if rb.isNA(group).any(): raise stop("group must not contain NA")
    group = rb.droplevels(rb.asFactor(group))
    n = len(group)
    p = _baselineProps(ngenes, baseline)
    G = p.size
    genes = [f"gene{i}" for i in range(1, G + 1)]

    def makeEffects(f, spec, name, what):
        m = _effectMatrix(G, f, spec, name, what)
        vs = m[:, 1:] - m[:, [0]]
        vs = pd.DataFrame(vs, index=genes, columns=rb.levels(f)[1:])
        if effects == "centred": m = m - ((m.max(axis=1) + m.min(axis=1)) / 2).reshape(-1, 1)
        m = pd.DataFrame(m, index=genes, columns=rb.levels(f))
        return dict(m=m, vs=vs)

    eff = makeEffects(group, de, "de", "group")
    lfc = eff["m"]
    lfcVsFirst = eff["vs"]
    loga = rb.log2(p).reshape(-1, 1) + lfc.to_numpy()[:, rb.asInteger(group) - 1]
    blfc = None
    if batch is not None:
        if rb.length(batch) != n or rb.isNA(batch).any(): raise stop("batch must have one level per sample, without NA")
        batch = rb.droplevels(rb.asFactor(batch))
        blfc = makeEffects(batch, be, "be", "batch")["m"]
        loga = loga + blfc.to_numpy()[:, rb.asInteger(batch) - 1]
    a = rb.rpow(2, loga)
    size = rb.colSums(a)
    a = a / size
    a = pd.DataFrame(a, index=genes, columns=[f"sample{i}" for i in range(1, n + 1)])
    return SimAbundance(abundance=a, group=group, lfc=lfc, batch=batch, blfc=blfc, baseline=p, lfcVsFirst=lfcVsFirst, deVsFirst=lfcVsFirst != 0, size=size)
