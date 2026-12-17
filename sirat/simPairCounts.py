"""simPairCounts.R: two classes of reads per gene (such as two alleles)."""

import numpy as np
import pandas as pd

from . import _rbase as rb
from ._rbase import stop
from ._rdata import RList, rclass
from ._rstats import plogis, rbinom, rnorm
from .engine import _groupExpand
from .simAbundance import SimAbundance, _effectMatrix
from .simCounts import simCounts


@rclass("simPairCounts")
class SimPairCounts(RList):
    """the result of simPairCounts() (R class "simPairCounts")"""


def simPairCounts(abundance, params=None, ratio=dict(prop=0.1, lfc=1, dist="null"), sigma=0.3, tau=0, library_size=2e7, group=None, composition=None):
    r"""Simulate Paired Counts with a Differential Ratio.

    Simulates, for every gene and sample, a pair of counts (A_1, A_2) whose total is a bulk RNA-seq
    count and whose split between the two classes (two alleles, two isoforms, or any two features
    sharing a total) can differ between groups. The totals T_{gi} come from simCounts; the log2
    ratio of gene g in sample i is

                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         eta_{gi} = \log_2\frac{pi_{gi}}{1 - pi_{gi}} = beta_{g,c(i)} + e_{gi}, \qquad e_{gi} \sim N(0, sigma_{gi}^2), \qquad sigma_{gi} = sigma_{c(i)}\, e^{tau z_g},

    with z_g \sim N(0, 1), and A_1 \sim \mathrm{Binomial}(T, pi), A_2 = T - A_1.

    Parameters
    ----------
    abundance
        a simAbundance object, or a numeric matrix (genes x samples) whose columns sum to 1; passed
        to simCounts.
    params
        a simParams object for the totals. Its dispersion level sets the biological coefficient of
        variation (BCV) of the totals, for example simParams(mean = log(0.6^2)) for a BCV of 0.6.
    ratio
        the differential ratio: list(prop, lfc, dist), drawn as de in simAbundance, whose prop and
        lfc may be given per group after the first (dist is one family for every group), named by
        level or in level order (as de in simAbundance), or a G x nlevels(group) matrix of
        log2-ratio effects beta.
    sigma
        standard deviation of the sample-to-sample variation of the log2 ratio within a group, >= 0;
        one value, or one per group (named by level or in level order).
    tau
        spread of the gene-wise variation of sigma on the log scale; with tau > 0, sigma is the
        median of the gene-wise values.
    library_size
        library sizes, passed to simCounts.
    group
        group labels, one per sample; needed only with a plain abundance matrix, otherwise taken
        from the simAbundance object.
    composition
        passed to simCounts.

    Returns
    -------
    A list of class "simPairCounts": A1, A2 and total (integer genes x samples, A1 + A2 = total), pi
    and eta (true proportion and log2 ratio per sample), sigma (the sigma_{gi} used, genes x
    samples), ratio (genes x groups effects beta), ratioVsFirst (genes x (groups - 1): beta of each
    later group minus the first), ratioDEVsFirst (ratioVsFirst != 0, the truth for each comparison
    with the first group), group, and counts, the simCounts result for the totals (including their
    own differential expression truth).

    Details
    -------
    The first group is the reference. With ratio given as a list, its effects are 0, so a gene
    without a differential ratio has pi = 1/2 on the eta scale, and ratioVsFirst is the log2-ratio
    change of each later group. The differential ratio is independent of any differential expression
    of the totals, which is set in simAbundance (use de = list(prop = 0) for totals without
    differential expression).

    Given the total T, A_1 has mean Tm and variance Tm(1 - m)\{1 + (T - 1)rho\}, with m = E(pi) and
    rho = \mathrm{var}(pi)/\{m(1 - m)\}, so the overdispersion relative to the binomial grows with
    the total and is 0 if and only if sigma = 0. With sigma > 0, E(pi) is pulled towards 1/2, so the
    log odds of the group-mean proportion are attenuated relative to beta; the truth is defined on
    the eta scale.

    Random numbers are drawn in the order: simCounts(), the ratio effects, z (G values), e (G x n
    values), the binomial split. With the same seed, total equals the counts of simCounts() alone.

    See Also
    --------
    simAbundance, simCounts

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    if group is None and isinstance(abundance, SimAbundance): group = abundance.group
    if group is None: raise stop("group is needed with a plain abundance matrix")
    if rb.isNA(group).any(): raise stop("group must not contain NA")
    group = rb.droplevels(rb.asFactor(group))
    if isinstance(sigma, dict): sigma = pd.Series(sigma)
    if not rb.isNumeric(sigma) or rb.isNA(sigma).any() or np.any(~np.isfinite(rb.dbl(sigma))) or np.any(rb.dbl(sigma) < 0): raise stop("sigma must be non-negative and finite")
    if rb.length(sigma) != 1 and rb.length(sigma) != len(group.categories): raise stop("sigma must have one value, or one per group level")
    if rb.length(sigma) > 1 and isinstance(sigma, pd.Series) and not isinstance(sigma.index, pd.RangeIndex) and set(map(str, sigma.index)) != set(group.categories): raise stop("names of sigma must be the group levels")
    if not rb.isNumeric(tau) or rb.length(tau) != 1 or not np.isfinite(tau) or tau < 0: raise stop("tau must be one non-negative number")
    if not (isinstance(ratio, (np.ndarray, pd.DataFrame)) and np.ndim(ratio) == 2) and not isinstance(ratio, dict): raise stop("ratio must be a list(prop, lfc, dist) or a G x nlevels(group) matrix")
    s = simCounts(abundance, params=params, library_size=library_size, group=group, composition=composition)
    total = s.counts
    G = total.shape[0]
    n = total.shape[1]
    if len(group) != n: raise stop("group must have one label per sample")
    beta = _effectMatrix(G, group, ratio, "ratio", "group")
    sg = _groupExpand(sigma, group, n, "sigma")
    z = rnorm(G)
    sgm = np.outer(rb.exp(tau * z), sg)
    eta = beta[:, rb.asInteger(group) - 1] + rnorm(G * n).reshape(G, n, order="F") * sgm
    pi = plogis(eta * rb.log(2))
    A1 = pd.DataFrame(rbinom(G * n, total.to_numpy(), pi).astype(np.int32).reshape(G, n, order="F"), index=total.index, columns=total.columns)
    eta = pd.DataFrame(eta, index=total.index, columns=total.columns)
    pi = pd.DataFrame(pi, index=total.index, columns=total.columns)
    sgm = pd.DataFrame(sgm, index=total.index, columns=total.columns)
    beta = pd.DataFrame(beta, index=total.index, columns=rb.levels(group))
    vs = beta.iloc[:, 1:].sub(beta.iloc[:, 0], axis=0)
    return SimPairCounts(A1=A1, A2=total - A1, total=total, pi=pi, eta=eta, sigma=sgm, ratio=beta, ratioVsFirst=vs, ratioDEVsFirst=vs != 0, group=group, counts=s)
