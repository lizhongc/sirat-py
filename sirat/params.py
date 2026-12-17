"""params.R: simParams() and its validation."""

import numpy as np

from . import _rbase as rb
from ._rbase import stop
from ._rdata import RList, rclass
from ._rstats import trigamma


@rclass("simParams")
class SimParams(RList):
    """the parameters made by simParams() (R class "simParams")"""


def simParams(dist=None, trend=None, mean=rb.log(0.04), var=trigamma(5), skewness=None, k=1, noisy=None, unit=None, duplication_rate=None, pcr_cycles=12, pcr_efficiency=0.8):
    r"""Parameters of the Smyth-Style Simulation.

    Collects the parameters of the biological variation used by simCounts, simFrac, simPairCounts
    and simTPM (where g is a transcript and delta is drawn per transcript or per gene, unit), and
    the PCR of the counts. The dispersion of gene g in sample i is phi_{gi} =
    T(mu_{gi})\,e^{m_{c(i)}}\,delta_g\,k_i, where T is the trend factor, m_{c(i)} the level mean of
    the sample's group, delta_g the gene-wise shape, drawn once per gene with E\logdelta_g = 0 and
    var(\logdelta_g) = var, and k_i equals k for the samples in noisy and 1 otherwise. So mean and
    var are the mean and variance of \log(e^{m}delta_g), the gene-wise dispersion at the plateau of
    the trend.

    Parameters
    ----------
    dist
        distribution of delta_g: "invchisq" (delta = s\,d/chi^2_d, with s chosen so that E\logdelta
        = 0), "lognormal" (\logdelta \sim N(0, 'var')) or "PTIII" (Pearson type III, a shifted and
        scaled gamma: log delta = sign(s) sqrt(var) (G - kappa) / sqrt(kappa) with G ~ Gamma(kappa)
        and kappa = 4/s^2, so that \logdelta has mean 0, variance var and skewness s = skewness).
    trend
        trend factor: "null" (1), "inverse" (1 + 1/mu) or "inv-sq" ((1 + 1/sqrt{mu})^2).
    mean
        log-scale level m of the dispersion, the mean of \log(e^{m}delta_g); the default log(0.04)
        is a BCV of 0.2. One number, or a vector with one value per group (named by group level, or
        in level order) for group-specific dispersion; see simCounts.
    var
        variance of \logdelta_g; for "invchisq", d = 2\,psi_1^{-1}('var'). var = 0 gives the same
        dispersion level for all genes.
    skewness
        skewness s of \logdelta_g, used only with dist = "PTIII": any finite number, positive for a
        long upper tail (hypervariable genes), negative for a long lower tail, 0 for the normal
        limit (the same as "lognormal"). None (default) uses the skewness of \logdelta_g under
        "invchisq" with the same var, -psigamma(a, 2) / trigamma(a)^1.5 with psi'(a) = var (about
        0.47 for the default var), so that only the shape beyond the third moment differs from
        "invchisq".
    k
        dispersion multiplier of noisy samples.
    noisy
        indices of the noisy samples, whose dispersions are multiplied by k; None (default) for
        none. They must be at most the number of samples simulated.
    unit
        used by simTPM only: "transcript" (default; one delta per transcript) or "gene" (one delta
        shared by the transcripts of a gene: they share the level of their dispersion, while their
        gamma draws stay independent, so their fluctuations are not coordinated). In simCounts every
        row has its own delta.
    duplication_rate
        expected fraction of reads that are PCR duplicates, strictly between 0 and 1, as in simBulk.
        None (default) means gamma-Poisson counts with no library step; NA turns PCR off in that
        group. One value, or one per group as for mean. See Details. Counts only: simTPM refuses it,
        since the PCR of reads is set in simFASTQ or simBulk.
    pcr_cycles
        number of PCR cycles, used only with a duplication_rate. One value, or one per group.
    pcr_efficiency
        PCR efficiency in (0, 1], the probability that a copy is duplicated in a cycle. One value,
        or one per group.

    Returns
    -------
    A list of class "simParams" with the fields above.

    Details
    -------
    The PCR arguments follow simBulk. A sample with PCR has M_gi ~ Poisson(rholambda_{gi}) starting
    molecules, which are amplified for pcr_cycles cycles and then read. rho, the number of molecules
    per expected read (library complexity over library size), is solved from duplication_rate d with
    the formula of simBulk, d = 1 - rho\,E[1 - \exp\{-X/(rho\,E X)\}], where X is the number of
    copies of one molecule. The rate does not depend on the library size. simCounts returns counts,
    not reads, so the rate is the expected duplicate fraction, not one counted in the output.

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    dist = rb.matchArg(dist, ["invchisq", "lognormal", "PTIII"])
    trend = rb.matchArg(trend, ["null", "inverse", "inv-sq"])
    unit = rb.matchArg(unit, ["transcript", "gene"])
    par = SimParams(dist=dist, trend=trend, mean=mean, var=var, skewness=skewness, k=k, noisy=noisy, unit=unit, duplication_rate=duplication_rate, pcr_cycles=pcr_cycles, pcr_efficiency=pcr_efficiency)
    return _validateParams(par)


def _validateParams(par):
    def scalar(x): return rb.isNumeric(x) and rb.length(x) == 1 and bool(np.all(np.isfinite(rb.dbl(x))))
    def vec(x): return rb.isNumeric(x) and rb.length(x) >= 1 and bool(np.all(np.isfinite(rb.dbl(x))))
    if not isinstance(par.dist, str) or par.dist not in ("invchisq", "lognormal", "PTIII"): raise stop("dist must be \"invchisq\", \"lognormal\" or \"PTIII\"")
    if not isinstance(par.trend, str) or par.trend not in ("null", "inverse", "inv-sq"): raise stop("trend must be \"null\", \"inverse\" or \"inv-sq\"")
    if not vec(par.mean): raise stop("mean must be finite numbers, one or one per group")
    if not scalar(par.var) or par.var < 0: raise stop("var must be a single non-negative number")
    if par.skewness is not None and not scalar(par.skewness): raise stop("skewness must be NULL or a single finite number")
    if not scalar(par.k) or par.k <= 0: raise stop("k must be a single positive number")
    nz = par.noisy
    if nz is not None and (not vec(nz) or np.any(rb.dbl(nz) < 1) or np.any(rb.dbl(nz) != np.round(rb.dbl(nz)))): raise stop("noisy must be NULL or sample indices (positive integers)")
    if not isinstance(par.unit, str) or par.unit not in ("transcript", "gene"): raise stop("unit must be \"transcript\" or \"gene\"")
    if not vec(par.pcr_cycles) or np.any(rb.dbl(par.pcr_cycles) < 0) or np.any(rb.dbl(par.pcr_cycles) != np.round(rb.dbl(par.pcr_cycles))): raise stop("pcr.cycles must be non-negative integers, one or one per group")
    d = par.duplication_rate
    if d is not None and (rb.length(d) < 1 or not (rb.isNumeric(d) or bool(np.all(rb.isNA(d)))) or np.any(~rb.isNA(d) & ((rb.dbl(d) <= 0) | (rb.dbl(d) >= 1)))): raise stop("duplication.rate must be NULL or numbers strictly between 0 and 1 (NA: no PCR), one or one per group")
    if not vec(par.pcr_efficiency) or np.any(rb.dbl(par.pcr_efficiency) <= 0) or np.any(rb.dbl(par.pcr_efficiency) > 1): raise stop("pcr.efficiency must be in (0, 1]")
    return par
