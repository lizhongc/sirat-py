"""simulate.R: transcript-level TPM (simTPM) and its reads (simFASTQ)."""

import gzip
import hashlib
import os
import re
import shutil
import tempfile

import numpy as np
import pandas as pd

from . import _rbase as rb
from ._rbase import stop
from ._rdata import RList, rclass
from .gencode import _readFasta
from .simBulk import simBulk
from .design import _DEFAULT_DE, _applyDesign, _checkDesign, _geneRows, makeDesign
from .params import SimParams, simParams
from .variation import _dispersion, _drawTPM, _perMillion


@rclass("simTPM")
class SimTPM(RList):
    """the result of simTPM() (R class "simTPM"); print() shows R's print.simTPM"""

    def __repr__(self):
        return _formatSimTPM(self)


def _checkBaseline(b):
    b = pd.DataFrame(b).copy()
    need = ["TranscriptID", "GeneID", "Baseline"]
    if not all(c in b.columns for c in need):
        raise stop("baseline must be a data frame with columns ", ", ".join(need), " (see makeBaseline())")
    if b["TranscriptID"].duplicated().any():
        raise stop("baseline has duplicated TranscriptID values")
    if not rb.isNumeric(b["Baseline"].to_numpy()) or b["Baseline"].isna().any() or (b["Baseline"] < 0).any() or rb.sum(b["Baseline"].to_numpy(dtype=float)) <= 0:
        raise stop("'Baseline' values must be non-negative with a positive sum")
    b["Baseline"] = b["Baseline"].to_numpy(dtype=float) / rb.sum(b["Baseline"].to_numpy(dtype=float))
    return b.reset_index(drop=True)


def simTPM(baseline, group, de=_DEFAULT_DE, params=None, library_size=5e7):
    r"""Simulate transcript-level TPM with a DTE / DTU structure.

    Step 2 of the simulation (step 1 is the baseline from makeBaseline(); step 3 is simFASTQ()). The
    design says which genes change in each non-reference group and how (see makeDesign()); the per-
    group means are the baseline with these effects applied, and every sample receives biological
    variation: a gamma draw around its group mean with dispersion phi_{ti} = T(mu_{ti}) \,
    delta_{u(t)} \, k_i \, e^{m_{g(i)}} (see simParams()). Every column is rescaled to 10^6.

    Parameters
    ----------
    baseline
        Data frame with columns TranscriptID, GeneID, Baseline (relative abundance on the TPM scale;
        normalised to sum to one) and optionally EffectiveLength, as returned by makeBaseline(). Its
        rows are the simulated transcripts. EffectiveLength is needed only for a dispersion trend.
    group
        Factor (or vector) of sample groups, one entry per sample. The first level is the reference
        group.
    de
        The differential design. Either a list with one element per case, list(DTE = list(prop, lfc,
        dist), DTU = ..., DTUswap = ..., DTEDTU = ...), from which makeDesign() draws a design
        independently for each non-reference level; or a design data frame (GeneID, level, case,
        lfc, isoform), for example from makeDesign() and edited, used as it is. In a design data
        frame, factor columns are read from their labels; DTU and DTEDTU take one isoform and
        DTUswap two distinct isoforms; and a row that leaves its gene unchanged against the
        reference level (for example a DTUswap of two isoforms that the centring of the gene's DTE
        or DTEDTU effects makes equal) is an error. list() gives no differential expression.
    params
        The biological variation, a list from simParams() (a plain list is completed by it); unit
        sets one gene-wise factor per transcript or per gene. PCR (duplication_rate) is not allowed:
        the PCR of reads is set in simFASTQ().
    library_size
        Library size (read pairs) per sample: one value or one per sample, each rounding to a whole
        number from 1 to 999999999. It gives the expected counts of a dispersion trend and is used
        by simFASTQ().
    x
        A simTPM object.

    Returns
    -------
    An object of class "simTPM", a list with

    tpm
              Matrix of TPM, one row per baseline transcript and one column per sample (named <group>_rep<k>); every column sums to 10^6.

    mean
              Noise-free TPM per group (one column per level of group), each column summing to 10^6.

    phi
              The dispersions, transcripts x samples.

    group
              The group factor.

    baseline
              The baseline data frame, Baseline normalised.

    design
              The design data frame: one row per differential gene and non-reference level.

    lfc
              Log2 effect of each transcript in each group against the baseline (transcripts x levels, before the rescaling to TPM; 0 for unexpressed transcripts). Centred across the groups for the expression cases, so the reference column is not 0 for a "DTE" or "DTEDTU" gene.

    lfcVsFirst
              Transcripts x non-reference levels: log2 effect against the reference group (before the rescaling to TPM; 0 for unexpressed transcripts).

    deVsFirst
              lfcVsFirst != 0: True if the transcript changes against the reference.

    gene.status
              Transcripts x non-reference levels: the case of its gene in that level, or "Null".

    size
              Total abundance of each group before the rescaling to TPM (the baseline sums to 1).

    library_size
              Library size per sample.

    params
              The simParams used.

    Details
    -------
    The log2 effects of the expression cases ("DTE", "DTEDTU") are centred on the midpoint of their
    range across the groups: a transcript changed by beta in one group gets +beta/2 there and
    -beta/2 in every other group (the idea of simAbundance(effects = "centred"), which centres on
    the mean). The group totals (size) then stay close to each other, so the rescaling to TPM hardly
    shifts the null transcripts. The usage cases ("DTU", "DTUswap") are not centred: they act on the
    gene's reference-group abundances, so the gene total equals that of the reference. The effects
    against the reference (lfcVsFirst) are those of the design.

    simBulk() adds only technical variation, so the biological variation between replicates is in
    tpm. The TPM is a per-molecule abundance: simBulk() gives each transcript reads in proportion to
    its TPM times its effective length. For a dispersion trend the expected count of transcript t in
    sample i is mu_{ti} = N_i M_{ti} \ell_t / sum_s M_{si} \ell_s, with N_i the library_size, M the
    group mean TPM and \ell the effective length.

    See Also
    --------
    makeBaseline(), simParams(), simFASTQ(), makeDesign(), registerCase()

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    if params is None: params = simParams()
    if rb.isNA(group).any(): raise stop("group must not contain NA")
    group = rb.asFactor(group)
    if len(group.categories) < 2: raise stop("group must have at least two levels")
    n = len(group)
    b = _checkBaseline(baseline)
    if not isinstance(params, SimParams): params = simParams(**dict(params))
    if params.duplication_rate is not None:
        raise stop("params$duplication.rate must be NULL: the PCR of reads is set in simFASTQ() or simBulk()")
    if params.noisy is not None and np.any(rb.dbl(params.noisy) > n): raise stop("params$noisy must index samples 1..", n)
    if not rb.isNumeric(library_size) or np.any(~np.isfinite(rb.dbl(library_size))) or np.any(rb.dbl(library_size) <= 0):
        raise stop("library.size must be positive and finite")
    library_size = rb.dbl(library_size)
    if library_size.size == 1: library_size = np.repeat(library_size, n)
    if library_size.size != n: raise stop("library.size must have one value or one per sample")
    if np.any((np.round(library_size) < 1) | (np.round(library_size) > 999999999)):
        raise stop("library.size must round to a whole number of read pairs from 1 to 999999999")

    rows = _geneRows(b)
    design = _checkDesign(de, b, group, rows) if isinstance(de, pd.DataFrame) else makeDesign(b, group, de)
    app = _applyDesign(b, group, design, rows)
    m = app["m"]
    design = app["design"]

    levs = rb.levels(group)
    tx = list(b["TranscriptID"])
    B = b["Baseline"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lfc = rb.log2(m / B.reshape(-1, 1))
        lfc[~np.isfinite(lfc)] = 0
        lfc = pd.DataFrame(lfc, index=tx, columns=levs)
        lfcVs = rb.log2(m[:, 1:] / m[:, [0]])
        lfcVs[~np.isfinite(lfcVs)] = 0
    lfcVs = pd.DataFrame(lfcVs, index=tx, columns=levs[1:])
    size = pd.Series(rb.colSums(m), index=levs)
    gstat = np.full((len(tx), len(levs) - 1), "Null", dtype=object)
    gi = [rows[g] for g in design["GeneID"]]
    lv = rb.match(design["level"], levs[1:])
    for r, i in enumerate(gi): gstat[i - 1, lv[r] - 1] = design["case"][r]
    gstat = pd.DataFrame(gstat, index=tx, columns=levs[1:])

    mean = _perMillion(m)
    M = mean[:, rb.asInteger(group) - 1]
    efflen = b["EffectiveLength"].to_numpy(dtype=float) if "EffectiveLength" in b.columns else None
    phi = _dispersion(M, efflen, library_size, group, b["GeneID"].to_numpy(dtype=object), params)
    tpm = _drawTPM(M, phi)

    codes = rb.asInteger(group)
    reps = np.zeros(n, dtype=np.int64)
    for c in np.unique(codes): reps[codes == c] = np.arange(1, np.sum(codes == c) + 1)
    samples = [f"{g}_rep{k}" for g, k in zip(np.asarray(group), reps)]
    tpm = pd.DataFrame(tpm, index=tx, columns=samples)
    phi = pd.DataFrame(phi, index=tx, columns=samples)
    mean = pd.DataFrame(mean, index=tx, columns=levs)
    return SimTPM(tpm=tpm, mean=mean, phi=phi, group=group, baseline=b, design=design, lfc=lfc, lfcVsFirst=lfcVs, deVsFirst=lfcVs != 0, gene_status=gstat, size=size, library_size=library_size, params=params)


def _formatSimTPM(x):
    out = [f"simTPM: {x.tpm.shape[0]} transcripts x {x.tpm.shape[1]} samples"]
    counts = np.bincount(rb.asInteger(x.group) - 1, minlength=len(x.group.categories))
    out.append("groups: " + ", ".join(f"{l} ({c})" for l, c in zip(rb.levels(x.group), counts)))
    ng = len(rb.unique(x.baseline["GeneID"]))
    for lev in rb.levels(x.group)[1:]:
        cs = list(x.design["case"][x.design["level"] == lev])
        st = [(k, cs.count(k)) for k in rb.sortStrings(set(cs))]
        out.append(f"{lev} vs {rb.levels(x.group)[0]}: " + ", ".join([f"{k} = {v}" for k, v in st] + [f"Null = {ng - sum(v for _, v in st)}"]) + " genes")
    return "\n".join(out)


def simFASTQ(x, transcript_file, output_dir, quality_profile="novaseqx-150", nthreads=1, **dots):
    r"""Simulate paired-end FASTQ files from a simulated TPM matrix.

    Step 3 of the simulation: each column of x$tpm, placed in FASTA order (FASTA transcripts that
    are not simulated get 0), is passed to simBulk() as the expression levels of one library with
    library size x$library.size, which writes <sample>_R1.fastq.gz and <sample>_R2.fastq.gz to
    output_dir. The sample names (<group>_rep<k>) become file names, so they must not be empty,
    contain / or \, or be . or ...

    Parameters
    ----------
    x
        A simTPM object from simTPM().
    transcript_file
        Transcriptome FASTA (GENCODE-style headers) that contains every simulated transcript; the
        reads are drawn from its sequences.
    output_dir
        Output directory for the FASTQ files and the metadata TSVs (created if needed). A folder
        holds a complete run exactly when it has targets.tsv.gz.
    quality_profile
        Quality profile passed to simBulk(): a built-in name ("novaseqx-150",
        "novaseqx-150-nextera", "novaseqx-100", "novaseq6000-100", "nextseq2000-66",
        "nextseq500-81") or a profile object from getQualityProfile() or estimateQualityProfile().
        The profile fixes the read length and adapter; fragment lengths follow the simBulk()
        defaults.
    nthreads
        Number of threads for simBulk(). The output does not depend on it.
    **dots
        Further arguments passed to simBulk(), e.g. degradation_rate, gc_bias, duplication_rate,
        optical_duplication_rate, strandedness, umi_length or background (a background file from
        backgroundSequences()). simFASTQ() sets expression_levels, output_prefix, library_size and
        simplify_transcript_names itself; passing any of them is an error.

    Returns
    -------
    Invisibly, the named vector of output file paths (the eight files plus any extra column files
    and background).

    Details
    -------
    Eight gzip TSV files are written to output_dir: counts (read pairs per transcript and library,
    from simBulk()), tpm (the TPM given to simBulk()), lfc (x$lfcVsFirst), transcript.status
    (x$deVsFirst as 0 / 1) and gene.status (one column per non-reference level; one row per gene for
    gene.status), design (x$design), settings (setting and value: the quality profile, the library
    sizes and every argument passed on to simBulk(), as R code, or as an MD5 checksum for long
    values such as a profile object), and targets (one row per sample: sample, R1, R2, I1 when this
    run puts UMIs in an index read, as file names in output_dir, so that the folder can be moved,
    and simBulk()'s adapter.dimers and, when molecules are simulated, library.complexity).

    Every further per-transcript column that simBulk() returns, such as EffectiveLength (with
    degradation_rate or gc_bias), NOptical (with optical_duplication_rate), and NMolecules and
    NObserved (when molecules are simulated), is written as <column>.tsv.gz in lower case, laid out
    like counts. With background (intronic, intergenic and rRNA reads), background.tsv.gz holds the
    background read pairs per record and library (ID, source, Length, one column per sample); counts
    keeps the transcript reads only. Every call simulates the reads again. The run is written to a
    hidden staging folder in output_dir and moved in only when it is complete, so a run that fails
    or is interrupted leaves output_dir as it was. Moving it in replaces the earlier run: its
    targets.tsv.gz goes first, then SIRAT's own files of that run that the new run does not write
    (the FASTQ files listed in its targets, such as I1 files, and the optional tables above), and
    targets.tsv.gz comes last. Other files in output_dir are left alone.

    See Also
    --------
    simTPM()

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    if not isinstance(x, SimTPM): raise stop("x must be made by simTPM()")
    set_ = [k.replace("_", ".") for k in dots if k.replace("_", ".") in ("expression.levels", "output.prefix", "library.size", "simplify.transcript.names")]
    if set_:
        raise stop("simFASTQ() sets ", ", ".join(set_), " itself (from x and output.dir); do not pass ", "them" if len(set_) > 1 else "it", " in ...")
    n = x.tpm.shape[1]
    sn = list(x.tpm.columns)
    if any(s == "" or re.search(r"[/\\]", s) or s in (".", "..") for s in sn):
        raise stop("sample names become file names: they must not be empty, contain '/' or '\\', or be '.' or '..'")

    output_dir = os.path.expanduser(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    output_dir = os.path.realpath(output_dir)

    stage = tempfile.mkdtemp(prefix=".simFASTQ-", dir=output_dir)
    staged = lambda f: os.path.join(stage, os.path.basename(f))
    try:
        out_files = _outputPaths(output_dir)
        settings = _runSettings(x, quality_profile, dots)

        contigs = _readFasta(transcript_file)
        k = rb.match(list(x.tpm.index), contigs["TranscriptID"])
        if np.any(k == 0):
            raise stop(int(np.sum(k == 0)), " simulated transcript(s) are absent from the FASTA")
        info = contigs[["TranscriptID", "Length", "GeneID"]].reset_index(drop=True)

        def inFasta(m, fill):
            m = pd.DataFrame(m)
            out = np.full((len(info), m.shape[1]), fill, dtype=object)
            out[k - 1, :] = m.to_numpy(dtype=object)
            return pd.DataFrame(out, columns=list(m.columns))
        tpm = inFasta(x.tpm, 0.0)

        rb.message("Simulating reads...")
        samples = list(tpm.columns)
        prefix = [os.path.join(stage, s) for s in samples]
        transcript_file = os.path.realpath(transcript_file)
        per_tx = {}
        bg = None
        targets = pd.DataFrame({"sample": samples, "R1": [s + "_R1.fastq.gz" for s in samples], "R2": [s + "_R2.fastq.gz" for s in samples]})
        for i in range(n):
            res = simBulk(transcript_file=transcript_file, expression_levels=tpm.iloc[:, i].to_numpy(dtype=float), output_prefix=prefix[i], library_size=float(np.round(x.library_size[i])), quality_profile=quality_profile, simplify_transcript_names=True, nthreads=nthreads, **dots)
            for col in [c for c in res.columns if c not in ("TranscriptID", "Length")]:
                if col not in per_tx:
                    per_tx[col] = pd.DataFrame(np.full((len(info), n), None, dtype=object), columns=samples)
                per_tx[col].iloc[:, i] = res[col].to_numpy(dtype=object)
            for a in ("adapter.dimers", "library.complexity"):
                if res.attrs.get(a) is not None:
                    if a not in targets.columns: targets[a] = pd.Series([None] * n, dtype=object)
                    targets.loc[i, a] = res.attrs[a]
            b = res.attrs.get("background")
            if b is not None:
                if bg is None: bg = b[["ID", "source", "Length"]].copy()
                bg[samples[i]] = b["NReads"].to_numpy()
        if dots.get("umi_length") is not None and dots["umi_length"] > 0 and (dots.get("umi_location") is None or rb.matchArg(dots["umi_location"], ["I1", "R1", "R2", "header"]) == "I1"):
            targets["I1"] = [os.path.basename(p + "_I1.fastq.gz") for p in prefix]

        rb.message("Saving metadata...")
        genes = list(dict.fromkeys(info["GeneID"]))
        gene = pd.DataFrame({"GeneID": genes})
        bgenes = set(x.baseline["GeneID"])
        for lev in x.gene_status.columns:
            st = np.array(["Null" if g in bgenes else None for g in genes], dtype=object)
            d = x.design[x.design["level"] == lev]
            gi = rb.match(d["GeneID"], genes)
            gv = d["case"].to_numpy(dtype=object)
            if (gi == 0).any():
                if len(gv) > 1: raise stop("NAs are not allowed in subscripted assignments")
                gi, gv = gi[gi > 0], gv[gi > 0]
            st[gi - 1] = gv
            gene[lev] = st
        cb = lambda a, b: pd.concat([info, b], axis=1)
        _writeTSV(cb(info, per_tx["NReads"]), staged(out_files["counts"]))
        _writeTSV(cb(info, tpm), staged(out_files["tpm"]))
        _writeTSV(cb(info, inFasta(x.lfcVsFirst, None)), staged(out_files["lfc"]))
        _writeTSV(pd.concat([info[["TranscriptID"]], inFasta(x.deVsFirst.astype(np.int64), None)], axis=1), staged(out_files["transcript"]))
        _writeTSV(gene, staged(out_files["gene"]))
        _writeTSV(x.design, staged(out_files["design"]))
        _writeTSV(settings, staged(out_files["settings"]))
        if bg is not None:
            out_files["background"] = os.path.join(output_dir, "background.tsv.gz")
            _writeTSV(bg, staged(out_files["background"]))
        for col in [c for c in per_tx if c != "NReads"]:
            f = os.path.join(output_dir, col.lower() + ".tsv.gz")
            _writeTSV(cb(info, per_tx[col]), staged(f))
            out_files[col.lower()] = f
        _writeTSV(targets, staged(out_files["targets"]))
        _publishRun(stage, output_dir)
        return out_files
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _publishRun(stage, dest):
    new = sorted(os.listdir(stage))
    blocked = [f for f in new if os.path.isdir(os.path.join(dest, f))]
    if blocked:
        raise stop("cannot replace '", os.path.join(dest, blocked[0]), "': it is a directory")
    old = ["background.tsv.gz", "effectivelength.tsv.gz", "noptical.tsv.gz", "nmolecules.tsv.gz", "nobserved.tsv.gz"]
    tg = os.path.join(dest, "targets.tsv.gz")
    if os.path.exists(tg):
        try:
            t0 = pd.read_csv(tg, sep="\t", dtype=str)
            old += [v for c in ("R1", "R2", "I1") if c in t0.columns for v in t0[c] if isinstance(v, str) and v != ""]
        except Exception:
            pass
        try:
            os.remove(tg)
        except OSError:
            raise stop("cannot remove '", tg, "' of the earlier run")
    for f in dict.fromkeys(os.path.basename(v) for v in old):
        if f not in new and os.path.lexists(os.path.join(dest, f)):
            try:
                os.remove(os.path.join(dest, f))
            except OSError:
                pass
    for f in [f for f in new if f != "targets.tsv.gz"] + ["targets.tsv.gz"]:
        try:
            os.replace(os.path.join(stage, f), os.path.join(dest, f))
        except OSError:
            raise stop("cannot move '", f, "' into '", dest, "'; the run in that folder is incomplete (no targets.tsv.gz)")



def _outputPaths(dest):
    names = ["counts", "targets", "tpm", "transcript", "gene", "lfc", "design", "settings"]
    files = ["counts.tsv.gz", "targets.tsv.gz", "tpm.tsv.gz", "transcript.status.tsv.gz", "gene.status.tsv.gz", "lfc.tsv.gz", "design.tsv.gz", "settings.tsv.gz"]
    return {k: os.path.join(dest, f) for k, f in zip(names, files)}


def _cell(v):
    """one value as write.table writes it (quote = FALSE): numbers with 15 significant digits,
    NA (also for NaN) as NA"""
    if v is None or v is pd.NA or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return "NA"
    return rb.asCharacter(v.item() if isinstance(v, np.generic) else v)


def _writeTSV(x, file):
    """write.table(x, gzfile(file), sep = "\\t", quote = FALSE, row.names = FALSE)"""
    x = pd.DataFrame(x)
    cols = [x[c].to_numpy(dtype=object) if not isinstance(x[c].dtype, pd.CategoricalDtype) else x[c].astype(object).to_numpy() for c in x.columns]
    with gzip.open(file, "wt", encoding="utf-8", newline="\n") as con:
        con.write("\t".join(str(c) for c in x.columns) + "\n")
        for r in range(len(x)):
            con.write("\t".join(_cell(c[r]) for c in cols) + "\n")
    return file


def _deparse(a):
    """deparse() of a setting value: R's text for strings, numbers, logicals, NULL, vectors and
    named lists (Python ints are written as R doubles, as R users write 2 for 2)"""
    if a is None: return "NULL"
    if isinstance(a, str): return '"' + a.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(a, (bool, np.bool_)): return "TRUE" if a else "FALSE"
    if isinstance(a, (int, float, np.integer, np.floating)): return _cell(a)
    if isinstance(a, dict): return "list(" + ", ".join(f"{k.replace('_', '.')} = {_deparse(v)}" for k, v in a.items()) + ")"
    v = np.asarray(a, dtype=object).reshape(-1)
    if v.size == 1: return _deparse(v[0])
    if v.size == 0: return "NULL"
    return "c(" + ", ".join(_deparse(e) for e in v) + ")"


def _runSettings(x, quality_profile, dots):
    v = {"quality.profile": quality_profile, "library.size": np.round(rb.dbl(x.library_size))}
    v.update({k.replace("_", "."): a for k, a in dots.items()})
    txt = []
    for a in v.values():
        d = _deparse(a) if not isinstance(a, RList) else None
        if d is not None and len(d) <= 200: txt.append(d)
        else: txt.append("md5:" + hashlib.md5(repr(a).encode()).hexdigest())
    return pd.DataFrame({"setting": list(v), "value": txt})
