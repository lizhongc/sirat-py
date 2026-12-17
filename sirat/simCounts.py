"""simCounts.R: gene-level counts (simCounts) and fractional counts (simFrac)."""

import numpy as np
import pandas as pd

from . import _rbase as rb
from ._rbase import stop
from ._rdata import RList, rclass
from .engine import _groupExpand, _pcrSamples, _simEngine
from .params import SimParams, _validateParams, simParams
from .simAbundance import SimAbundance


@rclass("simCounts")
class SimCounts(RList):
    """the result of simCounts() and simFrac() (R class "simCounts")"""


def _asMatrix(x):
    """as.matrix(x): values (G x n doubles) with row and column names (None if absent)"""
    if isinstance(x, pd.DataFrame):
        return x.to_numpy(), [str(i) for i in x.index] if not isinstance(x.index, pd.RangeIndex) else None, [str(c) for c in x.columns] if not isinstance(x.columns, pd.RangeIndex) else None
    a = np.asarray(x)
    return a.reshape(-1, 1) if a.ndim == 1 else a, None, None


def simCounts(abundance, params=None, library_size=2e7, group=None, composition=None):
    r"""Simulate Bulk RNA-Seq Counts from an Abundance Matrix.

    Expected counts are mu_{gi} = a_{gi} N_i with abundances a_{gi} (columns summing to 1, usually
    from simAbundance) and library sizes N_i. Dispersions are phi_{gi} =
    T(mu_{gi})\,e^{m_{c(i)}}\,delta_g\,k_i, with m_{c(i)} = params$mean of the sample's group and
    delta_g the gene-wise shape with log-mean 0 and k_i = params$k for the samples in params$noisy,
    1 otherwise (see simParams). Counts are gamma-Poisson or, if params$duplication.rate is given,
    drawn through Poisson starting molecules, PCR amplification and Poisson reads.

    Parameters
    ----------
    abundance
        a simAbundance object, or a numeric matrix (genes x samples) whose columns sum to 1.
    params
        a simParams object.
    library_size
        library sizes. One value is recycled and a vector of length n is used as given; any other
        length is an error. To draw sizes from a pool of real library sizes, pass library_size =
        sample(pool, n, replace = True). A simulated count above the largest R integer (2147483647)
        is an error.
    group
        group labels, one per sample; needed only with a plain abundance matrix when params$mean,
        params$duplication.rate or params$pcr.* have one value per group. Taken from a simAbundance
        object otherwise.
    composition
        "fixnull" (default): library sizes are multiplied by the totals S_i of the simAbundance
        object, so that non-DE genes keep mu_{gi} = p_g N_i exactly and the libraries of groups with
        DE are slightly larger, as in the published code of Law et al. (2014). "rescale": every
        library has its expected size library_size, so the rescaling of the abundances makes DE
        genes shift every other gene by -\log_2 S_i, which normalization removes. A plain abundance
        matrix carries no S_i, so its library sizes are used as given; requesting "fixnull"
        explicitly for a plain matrix is an error.

    Returns
    -------
    A list of class "simCounts": counts (integer genes x samples), mu, phi, delta (gene-wise shape
    factors, log-mean 0), samples (library size, k, and group and batch when known), lfc,
    lfcVsFirst, deVsFirst, blfc and size (from the simAbundance object, otherwise None), composition
    (the convention applied: "rescale" for a plain matrix) and params.

    Details
    -------
    With a vector params$mean, the gene-wise factor delta_g is drawn once per gene with log-mean 0
    and multiplied by e^{'mean'_{c(i)}} in group c(i): the groups differ in the level of their
    dispersions but the same genes are hypervariable in every group. This gives genes with equal
    means and unequal variances between groups when combined with de = list(prop = 0) in
    simAbundance, without PCR (see below). Likewise duplication_rate, pcr_cycles and pcr_efficiency
    may be given per group, for groups prepared with different library protocols; a group with
    duplication_rate = NA has no library step.

    In a sample with PCR, the reads are drawn at rate N^{mu}_i X_{gi}/sum_h X_{hi} with N^{mu}_i =
    sum_h mu_{hi}: the sequencer reads a fixed number of fragments from the amplified pool, so each
    PCR library keeps its expected size, and the sample-level variation of sum_h lambda_{hi} is not
    passed on. Samples without PCR are Poisson around lambda_{gi} and keep that variation. With PCR,
    mu_{gi} is therefore the target before amplification: the expected read count E[N^{mu}_i
    X_{gi}/sum_h X_{hi}] is in general not mu_{gi}, and it depends on the dispersions, so groups
    with equal mu_{gi} but different dispersions need not have equal mean counts, most visibly when
    a few genes take most of the library. A pool without molecules gives zero counts.

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    if params is None: params = simParams()
    explicit = composition is not None
    composition = rb.matchArg(composition, ["fixnull", "rescale"])
    frm = None
    if isinstance(abundance, SimAbundance):
        frm = abundance
        abundance = frm.abundance
        if group is None: group = frm.group
    abundance, rown, coln = _asMatrix(abundance)
    if not rb.isNumeric(abundance) or np.isnan(abundance).any() or np.any(abundance < 0): raise stop("abundance must be non-negative numbers without NA")
    abundance = abundance.astype(float)
    if np.any(np.abs(rb.colSums(abundance) - 1) > 1e-6): raise stop("the columns of abundance must sum to 1")
    G = abundance.shape[0]
    n = abundance.shape[1]
    if not isinstance(params, SimParams): raise stop("params must be made by simParams()")
    params = _validateParams(params)
    if not rb.isNumeric(library_size) or np.any(~np.isfinite(rb.dbl(library_size))) or np.any(rb.dbl(library_size) <= 0): raise stop("library.size must be positive and finite")
    library_size = rb.dbl(library_size)
    if library_size.size == 1:
        library_size = np.repeat(library_size, n)
    elif library_size.size != n:
        raise stop("library.size must have length 1 or n = ", n, "; to draw sizes from a pool, pass library.size = sample(pool, n, replace = TRUE)")
    if composition == "fixnull":
        if frm is None and explicit: raise stop("composition = \"fixnull\" needs a simAbundance object, which carries the totals S_i")
        if frm is not None: library_size = library_size * frm.size
        else: composition = "rescale"
    kvec = np.ones(n)
    if params.noisy is not None:
        if np.any(rb.dbl(params.noisy) > n): raise stop("params$noisy must index samples 1..n")
        kvec[rb.dbl(params.noisy).astype(np.int64) - 1] = params.k
    mu = abundance * library_size
    pcrvec = _pcrSamples(params, group, n)
    sim = _simEngine(mu, params, kvec, meanvec=_groupExpand(params.mean, group, n, "mean"), pcrvec=pcrvec)
    genes = [f"gene{i}" for i in range(1, G + 1)] if rown is None else rown
    samples = [f"sample{i}" for i in range(1, n + 1)] if coln is None else coln
    counts = pd.DataFrame(sim["counts"], index=genes, columns=samples)
    mu = pd.DataFrame(mu, index=genes, columns=samples)
    phi = pd.DataFrame(sim["phi"], index=genes, columns=samples)
    samp = pd.DataFrame({"library.size": library_size, "k": kvec}, index=samples)
    if group is not None: samp["group"] = rb.droplevels(rb.asFactor(group))
    if frm is not None and frm.batch is not None: samp["batch"] = frm.batch
    f = frm if frm is not None else {}
    return SimCounts(counts=counts, mu=mu, phi=phi, delta=sim["delta"], samples=samp, lfc=f.get("lfc"), lfcVsFirst=f.get("lfcVsFirst"), deVsFirst=f.get("deVsFirst"), blfc=f.get("blfc"), size=f.get("size"), composition=composition, params=params)


def simFrac(abundance, params=None, library_size=2e7, size=10, **kwargs):
    """Simulate Fractions with PCR Amplification.

    Simulates a library sequenced size times deeper than library_size and divides its counts by
    size. With duplication rate d in params (d = 0 if duplication_rate is None), the deeper library
    has duplication rate 1 - (1 - d)/'size': each unique molecule is read size times more often. The
    fractions are multiples of 1/size with the mean of counts at library size library_size, and
    their technical variance is that of the deeper library divided by size^2 (its variance-to-mean
    ratio divided by size), slightly above Poisson.

    Parameters
    ----------
    abundance
        a simAbundance object, or a numeric matrix (features x samples) whose columns sum to 1.
    params
        a simParams object. duplication_rate may be given per group but must not be NA.
    library_size
        library sizes of the fractions. One value, or one per sample, as in simCounts.
    size
        the depth factor and divisor of the counts. One integer greater than 1.
    **kwargs
        further arguments to simCounts, such as group or composition.

    Returns
    -------
    The "simCounts" list of simCounts, with counts, mu and samples$library.size divided by size and
    params as given.

    Details
    -------
    simCounts is called with library sizes library_size * size and duplication_rate 1 - (1 -
    d)/'size', the other parameters unchanged. Without PCR in params, the deeper library has
    duplication rate 1 - 1/'size', so on average each molecule gives size reads, one fraction unit.

    See Also
    --------
    simCounts

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    if params is None: params = simParams()
    if not rb.isNumeric(size) or rb.length(size) != 1 or not np.isfinite(size) or size <= 1 or size != round(size): raise stop("size must be one integer greater than 1")
    if not isinstance(params, SimParams): raise stop("params must be made by simParams()")
    d = params.duplication_rate
    if d is not None and rb.isNA(d).any(): raise stop("simFrac does not allow NA in duplication.rate")
    deep = params.copy()
    deep.duplication_rate = 1 - (1 if d is None else 1 - rb.num(d)) / size
    out = simCounts(abundance, deep, library_size=rb.num(library_size) * size, **kwargs)
    out.counts = out.counts / size
    out.mu = out.mu / size
    out.samples["library.size"] = out.samples["library.size"] / size
    out.params = params
    return out
