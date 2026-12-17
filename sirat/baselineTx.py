"""baselineTx.R: transcript-level baselines from salmon quantifications (makeBaseline)."""

import hashlib
import os
import re

import numpy as np
import pandas as pd
import platformdirs

from . import _rbase as rb
from ._rbase import stop
from ._rds import readRDS
from .abundanceModels import _abDraw, _abFit, _abPost, _abShift
from .baselineGene import _goodTuringProportions
from .gencode import _download, _gencodeTable, _headerField, _readFasta


def _readQuant(dir, ignore_after_bar=True):
    if isinstance(dir, str): dir = [dir]
    if not dir or not all(isinstance(d, str) for d in dir): raise stop("'dir' must be directories or quant.sf files")
    files = []
    for d in dir:
        d = os.path.expanduser(d)
        if os.path.isdir(d):
            found = []
            for r, ds, fs in os.walk(d, followlinks=True):
                ds[:] = [x for x in ds if not x.startswith(".")]
                found += [os.path.join(r, f) for f in fs if f == "quant.sf"]
            files += rb.sortStrings(found)
        elif os.path.exists(d): files.append(d)
        else: raise stop("'", d, "' does not exist")
    if not files:
        raise stop("no 'quant.sf' files found under ", ", ".join(f"'{d}'" for d in dir))
    rb.message("Found ", len(files), " quant.sf file(s)")

    cols = ["Name", "EffectiveLength", "NumReads"]
    def read_one(f):
        q = pd.read_csv(f, sep="\t", dtype={"Name": str})
        if not all(c in q.columns for c in cols):
            raise stop("'", f, "' is not a salmon quant.sf (needs ", ", ".join(cols), ")")
        name = q["Name"].to_numpy(dtype=object)
        id = np.array([re.sub(r"\|.*$", "", x) for x in name], dtype=object) if ignore_after_bar is True else name
        if pd.Index(id).duplicated().any():
            raise stop("duplicated transcript IDs in '", f, "'")
        reads = q["NumReads"].to_numpy(dtype=float)
        if not (rb.sum(reads) > 0):
            raise stop("'", f, "' has no reads (all NumReads zero)")
        return dict(id=id, name=name, reads=reads, efflen=q["EffectiveLength"].to_numpy(dtype=float))

    parts = [read_one(f) for f in files]
    ids = parts[0]["id"]
    def pick(what):
        cols_ = []
        for p in parts:
            if set(p["id"]) != set(ids):
                raise stop("quant.sf files do not share the same transcript set")
            cols_.append(p[what][rb.match(ids, p["id"]) - 1])
        return np.column_stack(cols_)
    return dict(transcript=ids, name=parts[0]["name"], reads=pick("reads"), efflen=pick("efflen"))


_builtin = pd.DataFrame({"assembly": ["hg38", "hg38", "hg38", "mm39", "mm39"], "release": ["48", "49", "50", "M38", "M39"], "file": ["GSE172421-H1975-gencode48.rds", "GSE172421-H1975-gencode49.rds", "GSE172421-H1975-gencode50.rds", "GSE227748-Basal-gencodeM38.rds", "GSE227748-Basal-gencodeM39.rds"], "md5": ["0d68d66d7fd8facf2dcf66a6ee231fef", "f0d6e6dbb5b178ed8136344a953109ad", "7fe61d31553228a78bff178de60475c9", "847e69a54b78ba28a930b0de1356c6e8", "8315e4bbd3109424f57b2505af90fe94"]})

_baselineURL = "https://raw.githubusercontent.com/lizhongc/SIRAT/main/data-raw/baselines"

options = dict(baselineURL=None)


def _md5sum(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _cachedBaseline(file, md5, cache):
    path = os.path.join(cache, file)
    if os.path.exists(path) and _md5sum(path) == md5: return path
    os.makedirs(cache, exist_ok=True)
    url = (options["baselineURL"] or _baselineURL) + "/" + file
    rb.message("Downloading ", url, " ...")
    _download(url, path)
    if _md5sum(path) != md5:
        os.unlink(path)
        raise stop("the download of ", url, " is damaged (md5 mismatch); try again")
    return path


def _builtinQuant(assembly, release, cache):
    b = _builtin[_builtin["assembly"] == assembly]
    if release is None: release = b["release"].iloc[-1]
    release = rb.asCharacter(release)
    if release not in list(b["release"]):
        raise stop("no built-in quantification for ", assembly, " release \"", release, "\"; available: ", ", ".join(b["release"]), " (or give 'dir')")
    k = b["release"] == release
    x = readRDS(_cachedBaseline(b["file"][k].iloc[0], b["md5"][k].iloc[0], cache))
    rb.message("Using the built-in salmon quantification: ", x.source)
    n = len(x.TranscriptID)
    reads = np.asarray(x.NumReads, dtype=float).reshape(n, -1, order="F")
    return dict(transcript=x.TranscriptID, name=x.TranscriptID, gene=x.GeneID, type=x.TranscriptType, release=release, reads=reads, efflen=np.repeat(np.asarray(x.EffectiveLength, dtype=float).reshape(-1, 1), reads.shape[1], axis=1))


def _annotateTx(q, set, fasta, tx2gene, assembly, release, cache):
    needGTF = set in ("canonical", "MANE")
    if needGTF and release is None:
        raise stop("set = \"", set, "\" needs 'assembly' and 'release' (GENCODE GTF tags)")
    state = dict(gtf=None, contigs=None)
    def getGTF():
        if state["gtf"] is None and release is not None:
            tbl = _gencodeTable(assembly, release, cache)
            m = rb.match(q["transcript"], tbl["TranscriptID"])
            gtf = tbl.iloc[np.maximum(m - 1, 0)].reset_index(drop=True).astype(object)
            gtf.loc[m == 0, :] = None
            state["gtf"] = gtf
            miss = rb.isNA(gtf["TranscriptID"])
            src = f"GENCODE {assembly} release {release}"
            if miss.all():
                raise stop("none of the ", miss.size, " salmon transcripts are in ", src, ": check that 'assembly' and 'release' match the salmon index")
            if miss.any():
                rb.warn(int(miss.sum()), " of ", miss.size, " salmon transcripts are not in ", src, " (e.g. ", ", ".join(np.asarray(q["transcript"])[miss][:3]), "); check that 'release' matches the salmon index")
        return state["gtf"]
    def fromFasta(col):
        if state["contigs"] is None:
            state["contigs"] = _readFasta(fasta)[["TranscriptID", "GeneID", "TranscriptType"]]
        idx = rb.match(q["transcript"], state["contigs"]["TranscriptID"])
        if (idx == 0).any():
            raise stop(int((idx == 0).sum()), " salmon transcript(s) are absent from the FASTA")
        return state["contigs"][col].to_numpy(dtype=object)[idx - 1]

    gene = _headerField(q["name"], 2) if q.get("gene") is None else np.asarray(q["gene"], dtype=object)
    if rb.isNA(gene).any():
        if fasta is not None:
            gene = fromFasta("GeneID")
        elif tx2gene is not None:
            tx2gene = pd.DataFrame(tx2gene)
            idx = rb.match(q["transcript"], tx2gene.iloc[:, 0])
            if (idx == 0).any():
                raise stop(int((idx == 0).sum()), " salmon transcript(s) are absent from 'tx2gene'")
            gene = tx2gene.iloc[:, 1].to_numpy(dtype=object)[idx - 1]
        elif getGTF() is not None:
            gene = getGTF()["GeneID"].to_numpy(dtype=object).copy()
            na = rb.isNA(gene)
            gene[na] = np.asarray(q["transcript"], dtype=object)[na]
        else:
            raise stop("cannot map transcripts to genes: the salmon 'Name' has no gene field; ", "provide 'fasta', 'tx2gene' or 'assembly' and 'release'")

    if set == "all": keep = np.ones(gene.size, dtype=bool)
    elif set == "protein_coding":
        type = _headerField(q["name"], 8) if q.get("type") is None else np.asarray(q["type"], dtype=object)
        if rb.isNA(type).any() and fasta is not None: type = fromFasta("TranscriptType")
        if rb.isNA(type).any() and getGTF() is not None: type = getGTF()["TranscriptType"].to_numpy(dtype=object)
        elif rb.isNA(type).any():
            raise stop("set = \"protein_coding\" needs transcript biotypes: GENCODE salmon names, ", "'fasta', or 'assembly' and 'release'")
        keep = ~rb.isNA(type) & (type == "protein_coding")
    else:
        g = getGTF()[set].to_numpy(dtype=object)
        keep = ~rb.isNA(g) & np.array([bool(v) if v is not None else False for v in g])
    if needGTF:
        kept = {g for g in gene[keep]}
        lost = [x for x in rb.unique(gene[rb.isNA(getGTF()["TranscriptID"])]) if x not in kept]
        if lost:
            rb.warn(len(lost), " gene(s) have no '", set, "' transcript among the salmon ", "transcripts found in the GTF and are left out")
    return pd.DataFrame({"GeneID": gene, "keep": keep})


def _geneShares(K, dist):
    def colShare(m): return m / rb.colSums(m)
    if dist == "observed": return rb.rowMeans(colShare(K))
    if dist == "GT": return rb.rowMeans(colShare(_goodTuringProportions(K)))
    if dist == "EB":
        cols = []
        for j in range(K.shape[1]):
            x = K[:, j]
            lam = _abPost(_abFit("LN2", x), x)
            cols.append(lam / rb.sum(lam))
        return rb.rowMeans(np.column_stack(cols))
    fits = [_abShift(_abFit(dist, K[:, i])) for i in range(K.shape[1])]
    fit = fits[0].copy()
    fit.par = rb.rowMeans(np.column_stack([f.par for f in fits]))
    y = _abDraw(fit, K.shape[0])
    p = rb.exp(y - y.max())
    return p / rb.sum(p)


def makeBaseline(dir=None, dist=None, set=None, assembly=None, release=None, fasta=None, tx2gene=None, ignore_after_bar=True, cache=None):
    r"""Per-transcript baseline from salmon quant.sf files.

    Two stages. Stage 1 gives each gene a share of reads p_g by dist, from the gene counts (salmon
    NumReads summed by gene and rounded). Stage 2 shares each gene among its kept transcripts in
    proportion to their reads (libraries pooled; equally if they have none) and converts to a per-
    molecule abundance, tau_t \propto p_g \varphi_t / \ell_t with \ell_t the effective length,
    because simBulk() multiplies the baseline by the effective length. A transcript with effective
    length 0 (shorter than any fragment) gets baseline 0.

    The FASTA and the GENCODE GTF are read only when the salmon Name lacks the genes or biotypes
    needed (and the GTF always for set = "canonical" or "MANE").

    Parameters
    ----------
    dir
        One or more directories, each searched recursively for quant.sf files (one per library,
        salmon's output layout), or paths of quant.sf files, so that the libraries of one condition
        can be picked. All files must share the same transcripts. None (the default) uses the built-
        in quantification of assembly and release (see Details).
    dist
        How the gene abundance is estimated (stage 1): "EB" (empirical Bayes, the default),
        "observed" (the salmon counts as they are), "GT" (Simple Good-Turing), "LN2" (mixture of two
        log-normals) or "Zipf" (power law). See Details.
    set
        Transcripts kept: "all" (all annotated transcripts, i.e. all salmon transcripts),
        "protein_coding" (transcript biotype), "canonical" (GENCODE tag Ensembl_canonical) or "MANE"
        (MANE_Select; human only).
    assembly
        GENCODE assembly key ("hg38", the default, or "mm39") and release (e.g. "50", "M39"). With
        dir = None they pick the built-in quantification; release = None then means the newest
        built-in release of the assembly (see Details). They also give the annotation GTF, needed
        for set = "canonical" or "MANE" and used as a fallback for genes and biotypes. Downloaded
        and cached on first use (into cache). They must match the annotation of the salmon index:
        transcripts are matched by ID including the version. Salmon transcripts missing from the GTF
        (another release, spike-ins) give a warning; such a transcript is its own gene, is not
        protein-coding, not canonical and not MANE, and genes that lose their canonical (or MANE)
        transcript this way are reported. If no salmon transcript is in the GTF, it is an error.
        Tags can also differ between releases for the same transcript ID, which cannot be detected.
    release
        GENCODE assembly key ("hg38", the default, or "mm39") and release (e.g. "50", "M39"). With
        dir = None they pick the built-in quantification; release = None then means the newest
        built-in release of the assembly (see Details). They also give the annotation GTF, needed
        for set = "canonical" or "MANE" and used as a fallback for genes and biotypes. Downloaded
        and cached on first use (into cache). They must match the annotation of the salmon index:
        transcripts are matched by ID including the version. Salmon transcripts missing from the GTF
        (another release, spike-ins) give a warning; such a transcript is its own gene, is not
        protein-coding, not canonical and not MANE, and genes that lose their canonical (or MANE)
        transcript this way are reported. If no salmon transcript is in the GTF, it is an error.
        Tags can also differ between releases for the same transcript ID, which cannot be detected.
    fasta
        Transcriptome FASTA, a fallback for genes and biotypes when the salmon Name lacks them.
    tx2gene
        Data frame (transcript, gene), a fallback for genes.
    ignore_after_bar
        If True (default), keep only the transcript ID before the first "|" in the Name column.
    cache
        Directory of the cached GTF and built-in quantifications.

    Returns
    -------
    At least 2 genes with reads are needed; otherwise the function stops. A data frame with one row
    per kept transcript and columns TranscriptID, GeneID, Baseline (relative abundance on the TPM
    scale, summing to one) and EffectiveLength (mean over libraries), to pass to simTPM().

    Details
    -------
    The distributions are fitted to the expressed genes (at least one read in any library); genes
    never seen get a baseline of zero. With several libraries:

            * "observed", "GT", "EB" keep each gene's identity; the gene shares of the libraries are averaged.

            * "EB" fits a mixture of two log-normals to the counts of each library as a Poisson compound (the expected count is log-normal mixture distributed and the count is Poisson around it) and draws each gene's expected count from its posterior given its count: well-expressed genes keep their observed abundance, genes with a few reads are drawn from the model.

            * "LN2" and "Zipf" fit the model to each library, average the fits on the log-proportion scale and draw one value per gene, assigned to the genes at random. A Zipf law fitted to all expressed genes is much too heavy at the top; it is kept for comparison.

    A gene keeps its stage-1 share whatever set is; only the split among its transcripts changes.

    Built-in quantification
    -----------------------
    With dir = None the baseline comes from a built-in salmon quantification, chosen by assembly and
    release:

            * "hg38", releases "48", "49" and "50" (the default): the H1975 lung adenocarcinoma cell line of GEO series GSE172421 (libraries SRR14286057, SRR14286058 and SRR14286059; paired-end, reverse stranded, about 30 million fragments each), salmon 2.3.1. The quality profile "nextseq500-81" was estimated from libraries of the same series.

            * "mm39", releases "M38" and "M39" (the default): the basal mammary epithelial cells of GEO series GSE227748 (libraries SRR23919851, SRR23919852 and SRR23919853; paired-end, unstranded, about 65 million fragments each), salmon 2.3.4.

    The quantifications are not installed with the package: the one chosen is downloaded on first
    use from the folder data-raw/baselines of <https://github.com/lizhongc/SIRAT> (1.5 to 2.6 MB
    each) into cache, its md5 checksum is checked, and later calls read it from there. Each is the
    same libraries quantified against the GENCODE transcriptome of that release, and holds the
    transcripts with at least one read in any library (e.g. 181,852 of 517,038 for human release
    49), with their reads in each library and their mean effective length. A simulation from it
    needs the transcript FASTA of the same release (e.g. gencode.v50.transcripts.fa.gz) for
    simFASTQ(); for set = "canonical" or "MANE" the GTF of the same release is used.

    See Also
    --------
    simTPM()

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    cache = os.path.expanduser(platformdirs.user_cache_dir("SIRAT") if cache is None else cache)
    dist = rb.matchArg(dist, ["EB", "observed", "GT", "LN2", "Zipf"])
    set = rb.matchArg(set, ["all", "protein_coding", "canonical", "MANE"])
    assembly = rb.matchArg(assembly, ["hg38", "mm39"])
    if dir is None:
        q = _builtinQuant(assembly, release, cache)
        release = q["release"]
    else:
        q = _readQuant(dir, ignore_after_bar)
    ann = _annotateTx(q, set, fasta, tx2gene, assembly, release, cache)
    if not ann["keep"].any():
        raise stop("no transcripts in set '", set, "'")

    genes = rb.sortStrings(rb.unique(ann["GeneID"]))
    gi = rb.match(ann["GeneID"], genes) - 1
    K = np.zeros((len(genes), q["reads"].shape[1]))
    np.add.at(K, gi, q["reads"])
    K = np.round(K)
    seen = rb.rowSums(K) > 0
    if seen.sum() < 2:
        raise stop("at least 2 genes with reads are needed to estimate a baseline; the quantification has ", int(seen.sum()))
    pg = np.zeros(len(genes))
    pg[seen] = _geneShares(K[seen, :], dist)

    keep = ann["keep"].to_numpy()
    gene = ann["GeneID"].to_numpy(dtype=object)[keep]
    r = rb.rowSums(q["reads"])[keep]
    ug = rb.unique(gene)
    tot = np.array([rb.sum(r[gene == g]) for g in ug])[rb.match(gene, ug) - 1]
    ntx = np.bincount(rb.match(gene, ug) - 1)[rb.match(gene, ug) - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(tot > 0, r / tot, 1 / ntx)
        el = rb.rowMeans(q["efflen"])[keep]
        tau = np.where(el > 0, pg[rb.match(gene, genes) - 1] * phi / el, 0)
    return pd.DataFrame({"TranscriptID": np.asarray(q["transcript"], dtype=object)[keep], "GeneID": gene, "Baseline": tau / rb.sum(tau), "EffectiveLength": el})
