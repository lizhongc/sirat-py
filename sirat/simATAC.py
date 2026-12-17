"""simATAC.R: paired-end reads of a bulk ATAC-seq library."""

import re
import shutil

import numpy as np
import pandas as pd

from . import _core
from . import _rbase as rb
from ._rbase import stop
from ._rdata import RList, rclass, sysdata
from ._rstats import runif
from .adapters import _readThrough
from .fraglen import _complexityForDuplication
from .qualityProfile import _getQualityProfile, _profileForC, _sQuote
from .simBulk import _illuminaHeader
from .utils import _bucketDir, _checkFile, _checkFlag, _checkNumber, _checkPrefix, _pcrBeta


@rclass("atacSampler")
class AtacSampler(RList):
    """the result of atacSampler() (R class "atacSampler")"""


def atacSampler(genome_file, regions, baseline=None, fragment_classes="gm12878", tn5_bias=None, window_width=500, n_proposals=1000, nthreads=1):
    r"""Tables of an ATAC-Seq Simulation Shared by All Samples.

    atacSampler prepares the regions of a bulk ATAC-seq simulation on a genome: for every region,
    the bounds of the Tn5 insertion preference and a Monte Carlo table from which the mean
    acceptance and the window probabilities of any sample follow. The result is passed to simATAC,
    once per sample.

    Parameters
    ----------
    genome_file
        character string giving the name of a FASTA or gzipped FASTA file of the genome, with one or
        more chromosomes; record names are cut at the first space, tab or |. A single chromosome,
        with or without chrM, is enough. Lower-case bases are read as upper case; bases other than
        A, C, G and T are treated as N.
    regions
        data frame with columns chr (chromosome names of genome_file) and summit (1-based summit
        positions), and optionally id (unique region names without spaces, : or ;; default region1,
        region2, ...). The windows summit - window_width/2 + 1 to summit + window_width/2 must not
        overlap and must lie on their chromosome; regions on chrM are not allowed.
    baseline
        None, or one value >= 0 per region: the baseline accessibility a_i, from which the log-
        intensity A_i = \log_2(10^6 a_i / sum a) of the intensity trend of simATAC is computed.
        Needed only for intensity_trend.
    fragment_classes
        the preset of fragment lengths and midpoint offsets; only "gm12878" (see Details).
    tn5_bias
        None (the default, no insertion preference) or "gm12878": the Tn5 preference at offsets -6
        to 6 of both insertions, measured on GM12878 libraries.
    window_width
        width of the window of a region (even), in which insertions are counted for the window
        probabilities and the FRiP; 500 by default, as in the presets.
    n_proposals
        Monte Carlo proposals per region and fragment class for the mean acceptance and the window
        probabilities. Their relative error is about sqrt{c/n} with c \approx 0.8 with the Tn5
        preference and 0 without; the error is the same in all samples with the same GC curve, so it
        acts as a fixed effect of the region.
    nthreads
        number of threads; the result does not depend on it.

    Returns
    -------
    An object of class atacSampler, a list with the regions (id, chr, summit), the settings, the
    Monte Carlo table omega (regions x 4 classes x 3 x 21; about 2 kB per region), the Tn5 bounds ml
    and mr, the log-intensities A, the background table bg (insertions in windows 0, 1, 2 x 21 GC
    bins) and the share rho of background insertions in windows without GC bias, the genome records
    and the length of chrM. It holds no sequence; simATAC reads genome_file again.

    Details
    -------
    A region fragment of length L whose midpoint lies D bases from the summit z has its insertion
    centres at x_L = z + D - \lfloor (L - 8)/2 \rfloor (0-based) and x_R = x_L + L - 9, and covers
    bases x_L - 4 to x_R + 4, the ATAC-seq read-end shifts of +4 and -5. The preset "gm12878" gives
    the lengths (20 to 2000 bp) of fragments whose midpoint lies in a window, in four classes
    (nucleosome-free up to 146 bp, mono-nucleosomal 147-293, di-nucleosomal 294-440, longer), the
    midpoint offsets D (-249 to 250) of each class, and the lengths of background fragments; it was
    measured on five public ENCODE GM12878 libraries.

    For each region and each of the four classes, n_proposals fragments are drawn from the presets,
    and their Tn5 weights, GC fractions and numbers of insertions in the window are accumulated on
    the GC grid of gc_bias. Since GC weights are interpolated linearly, these 4 x 63 numbers per
    region give the mean acceptance of each class, the mean acceptance Alpha and the window
    probabilities P1, P2 of every sample and every GC curve (simATAC); all samples share the same
    proposals.

    The background is the set of runs of A, C, G and T (of at least 20 bases) on every record other
    than chrM (or MT). The share of background insertions that fall in windows is estimated by Monte
    Carlo from 100,000 background fragments drawn as simATAC draws them (length, run, position and
    the Tn5 weights of both ends), tabulated by GC content so that simATAC can apply its gc_bias;
    with sequence bias that correlates with the regions, this share differs from the share of the
    genome that the windows cover.

    See Also
    --------
    simATAC

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    genome_file = _checkFile(genome_file, "genome.file")
    pre = _atacPreset(fragment_classes, "fragment.classes")

    if not isinstance(regions, pd.DataFrame) or not all(c in regions.columns for c in ("chr", "summit")): raise stop("regions must be a data frame with columns chr and summit.")
    K = len(regions)
    if K == 0: raise stop("regions has no rows.")
    if rb.isNA(regions["chr"].to_numpy(dtype=object)).any(): raise stop("regions$chr has missing values.")
    chr_ = [rb.asCharacter(c) for c in regions["chr"]]
    if any(c in ("chrM", "MT") for c in chr_): raise stop("regions must lie on nuclear chromosomes, not on chrM.")
    summit = regions["summit"].to_numpy()
    if not rb.isNumeric(summit) or np.any(~np.isfinite(rb.dbl(summit))) or np.any(rb.dbl(summit) < 1) or np.any(rb.dbl(summit) != np.round(rb.dbl(summit))) or np.any(rb.dbl(summit) > 2147483647): raise stop("regions$summit must be whole numbers from 1 (1-based positions).")
    summit = rb.dbl(summit).astype(np.int32)
    id_ = ["region%d" % k for k in range(1, K + 1)] if "id" not in regions.columns else [None if v is None or (isinstance(v, float) and np.isnan(v)) else rb.asCharacter(v) for v in regions["id"]]
    if any(v is None for v in id_) or len(set(id_)) < K or any(v in ("background", "chrM") for v in id_) or any(re.search(r"[\s:;]", v) for v in id_): raise stop("regions$id must be unique, without spaces, ':' or ';', and other than \"background\" and \"chrM\".")
    window_width = _checkNumber(window_width, "window.width", 2, 1e6, integer=True)
    if window_width % 2: raise stop("window.width must be even.")
    key = rb.collateKeys(chr_)
    o = np.array(sorted(range(K), key=lambda i: (key[i], summit[i]))) + 1
    co, so = [chr_[i - 1] for i in o], summit[o - 1].astype(np.int64)
    near = [i for i in range(K - 1) if co[i + 1] == co[i] and so[i + 1] - so[i] < window_width]
    if near: raise stop("the windows of regions ", o[near[0]], " and ", o[near[0] + 1], " overlap: summits must be at least window.width apart.")
    if baseline is not None:
        if not rb.isNumeric(baseline) or rb.length(baseline) != K or np.any(~np.isfinite(rb.dbl(baseline))) or np.any(rb.dbl(baseline) < 0) or np.all(rb.dbl(baseline) == 0): raise stop("baseline must be NULL or one finite value >= 0 per region, not all zero.")

    if tn5_bias is not None:
        if not (isinstance(tn5_bias, str) and tn5_bias == "gm12878"): raise stop("tn5.bias must be NULL (no preference) or \"gm12878\".")
        tn5_bias = pre.tn5
    n_proposals = _checkNumber(n_proposals, "n.proposals", 10, 1e6, integer=True)
    nthreads = _checkNumber(nthreads, "nthreads", 1, 1024, integer=True)
    seed = np.floor(runif(2) * 4294967296.0)

    chrnames = list(dict.fromkeys(chr_))
    b = _core.C_atacBuild({**_atacPresetArgs(pre, tn5_bias), "file": genome_file, "chrnames": chrnames, "chrid": (rb.match(chr_, chrnames) - 1).astype(np.int32), "summit": summit, "W": window_width, "n": n_proposals, "seed": seed, "nthreads": nthreads})

    A = None
    if baseline is not None:
        bl = rb.dbl(baseline)
        A = rb.log2(1e6 * bl / rb.sum(bl))
        A[bl == 0] = np.min(A[bl > 0])
    v = lambda k: np.atleast_1d(b[k])
    return AtacSampler(genome_file=genome_file, regions=pd.DataFrame({"id": id_, "chr": chr_, "summit": summit}), window_width=window_width, n_proposals=n_proposals, fragment_classes=fragment_classes, tn5=tn5_bias, omega=b["omega"], ml=v("ml"), mr=v("mr"), hasn=v("hasn"), A=A, bg=b["bg"], rho=_atacRho(b["bg"], np.ones(21)), records=pd.DataFrame({"name": list(v("name")), "length": v("length")}), chrM_length=b["chrm"])


def simATAC(sampler, accessibility, output_prefix, library_size=1e5, frip=0.3, mito_fraction=0, gc_bias=None, intensity_trend=None, quality_profile="novaseqx-150-nextera", simulate_sequencing_error=True, duplication_rate=None, pcr_cycles=12, pcr_efficiency=0.8, pcr_efficiency_sd=0, pcr_error_rate=0, optical_duplication_rate=0, adapter_dimer_rate=0, read_names=None, illumina_header=None, truth_in_read_names=False, read_order=None, molecule_table=False, compress_level=1, nthreads=1):
    r"""Generate Simulated Paired-End Bulk ATAC-Seq Reads.

    simATAC generates the paired-end reads of one bulk ATAC-seq sample, in two gzipped FASTQ files
    (R1 and R2), from the regions of an atacSampler and their accessibilities in the sample. Library
    molecules, PCR, duplicates, quality profiles, sequencing errors, read-through, read names and
    output are those of simBulk.

    Parameters
    ----------
    sampler
        the result of atacSampler.
    accessibility
        numeric vector, one value a_{ij} >= 0 per region of sampler: the accessibility of the
        regions in this sample, including its biological variation; simATAC adds only technical
        variation. Missing values are set to zero.
    output_prefix
        directory and start of the names of the output files, as in simBulk.
    library_size
        number of read pairs, at most 999,999,999.
    frip
        expected fraction of the nuclear insertions that fall in the windows of the regions (FRiP);
        it sets the share of region fragments among the nuclear fragments. It must lie between the
        FRiP of background alone and of regions alone (see Details); GM12878 libraries had 0.35 to
        0.51.
    mito_fraction
        fraction of fragments from chrM (0 by default; GM12878 libraries had 0.10 to 0.14). Must be
        0 if the genome has no chrM (or MT) record.
    gc_bias
        None (the default, no GC effect), "gm12878", or 21 positive weights for fragments with GC
        content 0, 0.05, ..., 1, interpolated linearly; only their ratios matter. The preset was
        measured on GM12878 background fragments relative to the Tn5 preference, so it is meant to
        be used with tn5_bias = "gm12878" in atacSampler.
    intensity_trend
        None (the default), or a slope s: the regions are weighted by 2^{s (A_i - \bar A)}, with A_i
        the log-intensity of the baseline of atacSampler. Per-sample slopes in published data sets
        had standard deviations of 0.008 (technical replicates) to 0.16.
    quality_profile
        a bulk quality profile with the Nextera adapter; "novaseqx-150-nextera" by default.
    simulate_sequencing_error
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    duplication_rate
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    pcr_cycles
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    pcr_efficiency
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    pcr_efficiency_sd
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    pcr_error_rate
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    optical_duplication_rate
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    adapter_dimer_rate
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    read_names
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    illumina_header
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    read_order
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    molecule_table
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    compress_level
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    nthreads
        as in simBulk. ATAC-seq libraries are unstranded and have no UMIs.
    truth_in_read_names
        logical; if True, the chromosome, positions, fragment length, source (the region id,
        background or chrM) and class (1 nucleosome-free, 2 mono-, 3 di-nucleosomal, 4 longer) of
        each read are written into its name: @R<number>:<chr>:<p1>:<p2>:<length>:<source>:<class>,
        or src= and cls= fields in Illumina names.

    Returns
    -------
    A data frame with one row per region: RegionID, NFragments (read pairs from the region,
    duplicates and optical copies included), Accessibility, Alpha, P1, P2 and c, and NOptical,
    NMolecules and NObserved as in simBulk when optical duplicates or library molecules are
    simulated. Attributes: background and chrM (read pairs from these sources), adapter.dimers,
    pi.sig and, with molecules, library.complexity. The molecule table has two more columns, source
    and class.

    Details
    -------
    Each fragment comes from chrM with probability mito_fraction; otherwise from a region with
    probability pi^{sig}, else from the background. A region is chosen with probability proportional
    to a_{ij} 2^{s(A_i - \bar A)} \baralpha_{ij}; its fragment has a class, a length of that class
    and a midpoint offset from the presets of the sampler. Acceptance (below) favours some classes,
    for example GC-rich nucleosome-free fragments at the summit, so the classes are proposed with
    shares that undo this: the accepted region fragments have the class shares of the preset for
    every GC curve and accessibility, up to the Monte Carlo error of the tables of atacSampler (see
    n_proposals). Background and chrM fragments have a background length and a uniform position. A
    fragment is then kept with probability proportional to its Tn5 weight at both ends (with
    tn5_bias) and its GC weight (with gc_bias), and otherwise redrawn within the same source, so the
    sources keep their shares.

    \baralpha_{ij} (Alpha) is the mean acceptance of region i in this sample, and P_1, P_2 are the
    probabilities that an accepted fragment of the region places one or two insertions in its
    window. With \bar k the mean of P_1 + 2P_2 over the regions and rho the share of background
    insertions in windows (estimated by atacSampler from background fragments drawn as here, so with
    the Tn5 and GC acceptance of this sample), the expected FRiP is pi^{sig} \bar k/2 + (1 -
    pi^{sig})rho, which gives pi^{sig} from frip. A fragment can also reach the window of a
    neighbouring region, so the FRiP of the library is slightly larger when regions are close.

    The insertion counts of region i are then compound Poisson with counting unit c = (P_1 +
    4P_2)/(P_1 + 2P_2) for a given accessibility, before duplicates, when the number of read pairs
    is Poisson. At the fixed library_size, with q the probability that a read pair comes from region
    i and m = P_1 + 2P_2, the variance-to-mean ratio is c - qm, close to c for a region with a small
    share of the library; insertions from the background and from neighbouring regions come on top.

    See Also
    --------
    atacSampler, simBulk

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    if illumina_header is None: illumina_header = {}
    if not isinstance(sampler, AtacSampler): raise stop("sampler must be made by atacSampler().")
    output_prefix = _checkPrefix(output_prefix)
    for a, v in [("simulate.sequencing.error", simulate_sequencing_error), ("truth.in.read.names", truth_in_read_names), ("molecule.table", molecule_table)]: _checkFlag(v, a)
    pre = _atacPreset(sampler.fragment_classes, "fragment.classes")
    K = len(sampler.regions)

    if not rb.isNumeric(accessibility) or rb.length(accessibility) != K: raise stop("accessibility must be one number per region of the sampler (", K, ").")
    accessibility = rb.dbl(accessibility)
    accessibility[np.isnan(accessibility)] = 0
    if np.any(~np.isfinite(accessibility)) or np.any(accessibility < 0): raise stop("accessibility must be finite and not negative.")
    library_size = _checkNumber(library_size, "library.size", 1, 999999999, integer=True)
    frip = _checkNumber(frip, "frip", 0, 1)
    mito_fraction = _checkNumber(mito_fraction, "mito.fraction", 0, 0.99)
    if mito_fraction > 0 and sampler.chrM_length == 0: raise stop("mito.fraction must be 0: genome.file has no chrM (or MT) record.")

    if gc_bias is not None:
        if isinstance(gc_bias, str) and gc_bias == "gm12878": gc_bias = pre.gc
        if not rb.isNumeric(gc_bias) or rb.length(gc_bias) != 21 or np.any(~np.isfinite(rb.dbl(gc_bias))) or np.any(rb.dbl(gc_bias) <= 0): raise stop("gc.bias must be NULL, \"gm12878\" or 21 positive weights for GC = 0, 0.05, ..., 1.")
        gc_bias = rb.dbl(gc_bias) / np.max(rb.dbl(gc_bias))
    trend = np.ones(K)
    if intensity_trend is not None:
        intensity_trend = _checkNumber(intensity_trend, "intensity.trend", -10, 10)
        if sampler.get("A") is None: raise stop("intensity.trend needs the baseline of atacSampler().")
        trend = rb.rpow(2.0, intensity_trend * (sampler.A - rb.mean(sampler.A)))

    gam = np.ones(21) if gc_bias is None else gc_bias
    omega = np.asarray(sampler.omega, dtype=float).reshape((K, 4, 3, 21), order="F")
    G = np.zeros((K, 4, 3))
    for m in range(4):
        for k in range(3): G[:, m, k] = rb.matvec(omega[:, m, k, :], gam) / sampler.n_proposals
    am = np.array([[rb.sum(G[i, m, :]) for m in range(4)] for i in range(K)]).reshape((K, 4))
    astar = accessibility * trend
    S = rb.colSums(astar.reshape(-1, 1) * am)
    if np.all(S == 0): raise stop("no region has a positive accessibility and acceptance.")
    with np.errstate(divide="ignore", invalid="ignore"):
        pim = np.where(S > 0, _atacClassShares(pre) / S, 0.0)
    pim = pim / rb.sum(pim)
    alpha = rb.matvec(am, pim)
    P = np.column_stack([rb.matvec(G[:, :, k], pim) for k in range(3)]) / np.where(alpha > 0, alpha, 1).reshape(-1, 1)
    w = astar * alpha

    kbar = rb.sum(w * (P[:, 1] + 2 * P[:, 2])) / rb.sum(w)
    rho = _atacRho(sampler.bg, gam)
    pisig = (frip - rho) / (kbar / 2 - rho)
    if not (pisig > 0 and pisig <= 1): raise stop("frip must be above ", rb.signif(rho, 3), " (background alone) and at most ", rb.signif(kbar / 2, 3), " (regions alone) for these regions and this sample.")

    qp = _getQualityProfile(quality_profile)
    if qp.get("protocol") is not None: raise stop("quality.profile ", _sQuote(qp.name), " is a droplet profile; use a bulk profile with the Nextera adapter.")
    if not (isinstance(qp.adapter, str) and qp.adapter == "nextera"): raise stop("quality.profile must have the Nextera adapter (ATAC-seq libraries), e.g. \"novaseqx-150-nextera\".")
    qprof = _profileForC(qp) if rb.isTRUE(simulate_sequencing_error) else None
    read_names = rb.matchArg(read_names, ["simple", "illumina"])
    illum = _illuminaHeader(illumina_header, library_size) if read_names == "illumina" else None
    rt = _readThrough(qp.adapter, illum["index"] if illum is not None else None)
    adapter_dimer_rate = _checkNumber(adapter_dimer_rate, "adapter.dimer.rate", 0, 0.5)
    optical_duplication_rate = _checkNumber(optical_duplication_rate, "optical.duplication.rate", 0, 0.5)

    read_order = rb.matchArg(read_order, ["chunk", "global"])
    pcr_cycles = _checkNumber(pcr_cycles, "pcr.cycles", 0, 30, integer=True)
    pcr_efficiency = _checkNumber(pcr_efficiency, "pcr.efficiency", 0, 1)
    if pcr_efficiency == 0: raise stop("pcr.efficiency must be positive.")
    pcr_efficiency_sd = _checkNumber(pcr_efficiency_sd, "pcr.efficiency.sd", 0, 1)
    pcr_error_rate = _checkNumber(pcr_error_rate, "pcr.error.rate", 0, 0.1)
    eta = _pcrBeta(pcr_efficiency, pcr_efficiency_sd, "pcr.efficiency.sd")
    mol = None
    try:
        if duplication_rate is not None or molecule_table or read_order == "global":
            complexity = 0.0
            if duplication_rate is not None:
                duplication_rate = _checkNumber(duplication_rate, "duplication.rate", 0, 1)
                if duplication_rate == 0 or duplication_rate == 1: raise stop("duplication.rate must be strictly between 0 and 1.")
                complexity = float(np.round(_complexityForDuplication(duplication_rate, library_size, pcr_cycles, pcr_efficiency, eta[0], eta[1])))
            mol = {"complexity": complexity, "cycles": pcr_cycles, "eta": pcr_efficiency, "eta.a": eta[0], "eta.b": eta[1], "pcr.err": pcr_error_rate, "umi.len": 0, "umi.loc": 0, "spacer": "", "global": read_order == "global", "table": molecule_table, "tmpdir": ""}
            if read_order == "global": mol["tmpdir"] = _bucketDir()
        nthreads = _checkNumber(nthreads, "nthreads", 1, 1024, integer=True)
        compress_level = _checkNumber(compress_level, "compress.level", 0, 9, integer=True)

        seed = np.floor(runif(2) * 4294967296.0)
        rg = sampler.regions
        chrnames = list(dict.fromkeys(rg["chr"]))
        s = _core.C_simATAC({**_atacPresetArgs(pre, sampler.tn5), "file": sampler.genome_file, "chrnames": chrnames, "chrid": (rb.match(list(rg["chr"]), chrnames) - 1).astype(np.int32), "summit": rg["summit"].to_numpy(dtype=np.int32), "W": sampler.window_width, "ml": sampler.ml, "mr": sampler.mr, "hasn": sampler.hasn, "w": w.astype(float), "pim": pim.astype(float), "pisig": pisig, "pimt": mito_fraction, "gcw": gc_bias, "srcname": list(rg["id"]) + ["background", "chrM"], "prefix": output_prefix, "qprof": qprof, "read.length": qp.length, "nfrag": library_size, "truth": rb.isTRUE(truth_in_read_names), "strand": 0, "nthreads": nthreads, "level": compress_level, "optical": optical_duplication_rate, "rt": rt, "dimer": adapter_dimer_rate, "illum": illum, "mol": mol, "seed": seed})
    finally:
        if mol is not None and mol["tmpdir"]: shutil.rmtree(mol["tmpdir"], ignore_errors=True)

    v = lambda k: np.atleast_1d(s[k])
    nreads = v("nreads")
    res = pd.DataFrame({"RegionID": list(rg["id"]), "NFragments": nreads[:K], "Accessibility": accessibility, "Alpha": alpha, "P1": P[:, 1], "P2": P[:, 2]})
    with np.errstate(divide="ignore", invalid="ignore"):
        res["c"] = np.where(res["P1"] + res["P2"] > 0, (res["P1"] + 4 * res["P2"]) / (res["P1"] + 2 * res["P2"]), np.nan)
    if optical_duplication_rate > 0: res["NOptical"] = v("noptical")[:K]
    if mol is not None:
        res["NMolecules"] = v("nmolecules")[:K]
        res["NObserved"] = v("nobserved")[:K]
        res.attrs["library.complexity"] = complexity if complexity > 0 else library_size
    res.attrs["background"] = nreads[K]
    res.attrs["chrM"] = nreads[K + 1]
    res.attrs["adapter.dimers"] = s["ndimer"]
    res.attrs["pi.sig"] = pisig
    return res


def _atacRho(bg, gam):
    v = rb.matvec(np.asarray(bg, dtype=float).reshape((3, 21), order="F"), gam)
    return (v[1] + 2 * v[2]) / (2 * rb.sum(v)) if rb.sum(v) > 0 else 0.0


def _atacPreset(x, what):
    a = sysdata().atacPresets
    if not isinstance(x, str) or x not in a: raise stop(what, " must be one of ", ", ".join(_sQuote(k) for k in a), ".")
    return a[x]


def _atacClassShares(pre):
    p = np.asarray(pre.region_length, dtype=float)
    grp = np.searchsorted(np.asarray(pre.class_breaks, dtype=float) + 1, np.arange(1, p.size + 1), side="right") + 1
    return np.array([rb.sum(p[grp == g]) for g in np.unique(grp)]) / rb.sum(p)


def _atacPresetArgs(pre, tn5):
    L = np.arange(int(pre.length_range[0]), int(pre.length_range[1]) + 1)
    f = lambda a: np.asarray(a, dtype=float)
    return {"lmin": int(pre.length_range[0]), "lmax": int(pre.length_range[1]), "brk": np.asarray(pre.class_breaks).astype(np.int32), "lenw": f(pre.region_length)[L - 1], "bglenw": f(pre.background_length)[L - 1], "offw": np.asfortranarray(f(pre.offset)[1:, :]), "tn5": None if tn5 is None else np.asfortranarray(f(tn5))}
