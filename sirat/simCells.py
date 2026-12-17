"""simCells.R: reads of a droplet single-cell library (10x Genomics v2/v3, Drop-seq)."""

import re
import shutil

import numpy as np
import pandas as pd

from . import _core
from . import _rbase as rb
from ._rbase import stop
from ._rdata import RList
from ._rstats import runif
from .moleculesFromCounts import _hasNames
from .qualityProfile import _profileForC, _profiles, _sQuote
from .scanFasta import scanFasta
from .simBulk import _illuminaHeader
from .utils import _bucketDir, _checkFile, _checkFlag, _checkNumber, _checkPrefix, _nonzero, _pcrBeta

_LAYOUT = {"10x-v3": dict(bc=16, umi=12, index=8), "10x-v2": dict(bc=16, umi=10, index=8), "dropseq": dict(bc=12, umi=8, index=0)}


def simCells(transcript_file, molecules, output_prefix, library_size=1e6, quality_profile="novaseq-10x", simulate_sequencing_error=True, pcr_cycles=12, pcr_efficiency=0.8, pcr_efficiency_sd=None, pcr_error_rate=0, optical_duplication_rate=0, illumina_header=None, truth_in_read_names=False, simplify_transcript_names=False, read_order=None, molecule_table=False, compress_level=1, nthreads=1):
    """Simulate a Droplet Single-Cell RNA-seq Library.

    simCells simulates the reads of a droplet 3' single-cell library (10x Chromium 3' v3 or v2, or
    Drop-seq) from a matrix of captured molecules per cell and transcript: a barcode and UMI read
    (R1), a 3'-anchored cDNA read (R2) and, for 10x, a sample index read (I1), written as gzipped
    FASTQ files per lane in the 10x naming convention.

    Parameters
    ----------
    transcript_file
        FASTA or gzipped FASTA file of transcript sequences, as for simBulk; each transcript ends at
        its poly(A) site.
    molecules
        matrix (dense, or sparse of any class of the Matrix package) of captured molecules: one row
        per cell, with the cell barcode as row name (16 bases for 10x, 12 for Drop-seq, as the
        profile's protocol requires), and one column per transcript, with the transcript name as
        column name. These are the biological truth; cell types and their expression are prepared
        upstream, and loadDroplets adds what the droplet run adds to a pool of cells: multiplets,
        empty droplets and ambient molecules, with a truth table.
    output_prefix
        directory and sample name of the output files: <output_prefix>_S1_L00<lane>_R1_001.fastq.gz,
        _R2_, and _I1_ for 10x, one set per lane, plus <output_prefix>_molecules.tsv.gz when
        molecule_table = True. Existing files are overwritten. The files are written as
        <name>.<pid>.part (<pid>: the process id) and renamed one by one when the run is complete,
        so a run that fails or is interrupted leaves earlier files of the same names unchanged; only
        a failure of the renaming itself (for example a file locked by another program) can leave
        some files replaced and others not. Do not run two simulations with the same output names at
        the same time.
    library_size
        number of reads. Sequencing saturation follows from the reads per molecule.
    quality_profile
        name of a built-in droplet profile. The profile is the library: it fixes the protocol (the
        layout of read 1 and the index read), the lengths of both reads, the quality strings and
        sequencing errors (R1 and I1 use its first-mate chain, R2 its second), the rate of TSO reads
        and the distribution of the read-2 start from the transcript's 3' end, all measured on one
        public run. There are no other library parameters, and estimated or modified profiles are
        not accepted. "novaseq-10x" (default)  10x 3' v3: 16-base barcode, 12-base UMI, I1
        R1 28, R2 91  NovaSeq 6000, 10x PBMC 1k v3; TSO 3.6% (7.7% of them at the 5' end), start
        median 234 "novaseq-10x-v2"         10x 3' v2: 16-base barcode, 10-base UMI, I1           R1
        28, R2 91  the 10x PBMC 1k v2 library of the same run; TSO 2.7% (12.5% at the 5' end), start
        median 214 "novaseq-10x-nuclei"     10x 3' v3 layout (v3.1 chemistry), I1                 R1
        28, R2 90  NovaSeq 6000, 10x 1k mouse kidney nuclei; TSO 6.3% (7.5% at the 5' end), start
        median 271 "nextseq-dropseq"        Drop-seq: 12-base barcode, 8-base UMI, no index read  R1
        20, R2 50  NextSeq 500, Macosko et al. (2015); no TSO reads, nominal error rates Read 1 is
        the barcode, the UMI and poly-T up to the profile's read-1 length (two bases for v2 on a
        28-cycle read). The start medians are for transcripts of 500-1000 bases. Read 1 cannot be
        aligned to the genome, so the error rates of a droplet run cannot be measured on it: the
        three 10x profiles take the calibrated error rates and substitutions of the bulk profile
        "novaseq6000-100" (see simBulk), from the same instrument with the same quality values.
    simulate_sequencing_error
        logical; if False, every quality is H and there are no errors.
    pcr_cycles
        PCR amplification of each molecule, as in simBulk. The efficiency varies between molecules
        with a standard deviation of 0.15 by default, the value at which the reads per molecule of
        the single-stage model match Cell Ranger's molecule files of a PBMC run and a nuclei run
        (the share of molecules with a single read in particular); the real workflow amplifies
        twice, before and after fragmentation, and the wider spread of one stage stands in for the
        two.
    pcr_efficiency
        PCR amplification of each molecule, as in simBulk. The efficiency varies between molecules
        with a standard deviation of 0.15 by default, the value at which the reads per molecule of
        the single-stage model match Cell Ranger's molecule files of a PBMC run and a nuclei run
        (the share of molecules with a single read in particular); the real workflow amplifies
        twice, before and after fragmentation, and the wider spread of one stage stands in for the
        two.
    pcr_efficiency_sd
        PCR amplification of each molecule, as in simBulk. The efficiency varies between molecules
        with a standard deviation of 0.15 by default, the value at which the reads per molecule of
        the single-stage model match Cell Ranger's molecule files of a PBMC run and a nuclei run
        (the share of molecules with a single read in particular); the real workflow amplifies
        twice, before and after fragmentation, and the wider spread of one stage stands in for the
        two.
    pcr_error_rate
        probability that a base is substituted when a copy is made in PCR, as in simBulk: errors are
        inherited by later copies, in the UMI and in the cDNA, so that reads of one molecule can
        carry different UMIs and different cDNA bases. Substitutions are drawn over the UMI and the
        part of the cDNA that reads can show (the 3' bases from which read 2 can start, as far as
        the read-2 start distribution of the profile reaches, and, with TSO reads, the 5' bases that
        read 2 shows), which is exact for the output and keeps the work per molecule bounded; rates
        above about 0.001 make many copies distinct and need memory in proportion.
    optical_duplication_rate
        expected fraction of reads that are optical duplicates (0 to 0.5), as in simBulk: each read
        after the first of a chunk is, with this probability, a copy of the read just before it, the
        same molecule, PCR sequence type, start and TSO flag with new qualities and errors, written
        right after its source so that its Illumina name is the neighbouring well of the same tile.
    illumina_header
        list with instrument, run, flowcell, index (the sample index: the 8 bases of the I1 read,
        "ACGTACGT" if not given; anything else is an error) and lanes, as in simBulk. Read names are
        always Illumina names.
    truth_in_read_names
        logical; if True, the comment of every read name carries
        cb=<barcode>;umi=<UMI>;tx=<transcript>;s=<distance>;m=<molecule>, with ;tso=1 after the
        distance for a TSO read and ;opt=1 at the end for an optical copy.
    simplify_transcript_names
        logical; cut transcript names at the first space, tab or | before matching the column names.
    read_order
        "chunk" (default) shuffles the reads within chunks of molecules, which keeps the reads of a
        molecule close together in the files; "global" shuffles all reads through temporary files in
        tempdir(), so that any part of the files (the first lane, the head of a file) is a random
        subsample of the library, as in simBulk. Both give the same reads.
    molecule_table
        logical; write one row per molecule: molecule, cell, transcript, UMI, efficiency, copies and
        reads (and, with optical copies, their number).
    compress_level
        as in simBulk.
    nthreads
        as in simBulk.

    Returns
    -------
    A list with cells (barcode, molecules, molecules observed in at least one read, reads, and with
    optical_duplication_rate > 0 the reads that are optical copies), transcripts (the same per
    transcript), protocol (the protocol of the profile), library_size and duplication, the fraction
    of reads that are not the first read of their molecule.

    Details
    -------
    Every molecule of molecules is captured at the 3' end of its transcript and amplified by PCR;
    the reads are drawn from the pool of copies, so reads of one molecule are duplicates, as
    sequencing saturation and UMI counting assume. The cDNA is amplified before it is fragmented, so
    each read has its own position: R2 starts s bases before the transcript's end, with s drawn from
    the profile's start.dist truncated at the transcript length, reads the sense strand towards the
    poly(A) tail and continues in A past the end; with the profile's tso.rate, a read is instead a
    TSO read: the template-switch oligo and GGG, then the transcript from a start drawn in the same
    way, since template switching happens mostly where reverse transcription stopped early, on short
    cDNA; the profile's tso.5prime of the TSO reads come from full-length cDNA and start at the 5'
    end of the transcript (s equal to its length). Both shares were measured on the run of the
    profile, from the reads that begin with the oligo. R1 is the barcode followed by the UMI, then
    poly-T to the profile's first read length (none for v3 and Drop-seq, two bases for v2 on this
    run); barcode and UMI are sequenced with the quality and error model of the profile, which gives
    the barcode and UMI errors that correction and deduplication tools handle; with pcr_error_rate >
    0 the UMI also carries the substitutions of its PCR lineage, which sequencing does not see as
    low-quality bases. Reads are written in random order within chunks of molecules (or in global
    random order) and spread over the lanes in order, in parts that differ by at most one read; the
    output does not depend on nthreads. Not simulated: reads from outside the transcripts given,
    antisense reads, 5' assays. Multiplets, empty droplets and ambient molecules come from
    loadDroplets. Intronic reads of nuclei or unspliced RNA come from internal priming at A-rich
    stretches of the pre-mRNA, which the simulator reproduces when each priming site is given as a
    transcript ending at the site (the gene sequence upstream of an A-rich window) with its
    molecules.

    See Also
    --------
    simBulk, loadDroplets, moleculesFromCounts, estimateQualityProfile

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    sd_default = pcr_efficiency_sd is None
    if sd_default: pcr_efficiency_sd = 0.15
    if illumina_header is None: illumina_header = {}
    read_order = rb.matchArg(read_order, ["chunk", "global"])
    transcript_file = _checkFile(transcript_file, "transcript.file")
    output_prefix = _checkPrefix(output_prefix)
    library_size = _checkNumber(library_size, "library.size", 1, 999999999, integer=True)
    for a, v in [("simulate.sequencing.error", simulate_sequencing_error), ("truth.in.read.names", truth_in_read_names), ("simplify.transcript.names", simplify_transcript_names), ("molecule.table", molecule_table)]: _checkFlag(v, a)

    profiles = _profiles()
    droplet = [k for k, p in profiles.items() if p.get("protocol") is not None]
    if not isinstance(quality_profile, str) or quality_profile not in droplet: raise stop("quality.profile must be one of the built-in droplet profiles: ", ", ".join(_sQuote(d) for d in droplet), ".")
    qp = profiles[quality_profile]
    protocol = qp.protocol
    lay = _LAYOUT[protocol]
    read1_length = int(qp.length1)
    read2_length = int(qp.length2)
    qprof = _profileForC(qp) if simulate_sequencing_error else None
    startcum = rb.cumsum(rb.dbl(qp.start_dist))
    tso_rate = qp.tso_rate
    tso_5prime = 0 if qp.get("tso_5prime") is None else qp.tso_5prime

    pcr_cycles = _checkNumber(pcr_cycles, "pcr.cycles", 0, 30, integer=True)
    pcr_efficiency = _checkNumber(pcr_efficiency, "pcr.efficiency", 0, 1)
    if pcr_efficiency == 0: raise stop("pcr.efficiency must be positive.")
    pcr_efficiency_sd = _checkNumber(pcr_efficiency_sd, "pcr.efficiency.sd", 0, 1)
    pcr_error_rate = _checkNumber(pcr_error_rate, "pcr.error.rate", 0, 0.1)
    optical_duplication_rate = _checkNumber(optical_duplication_rate, "optical.duplication.rate", 0, 0.5)
    eta = _pcrBeta(pcr_efficiency, pcr_efficiency_sd, "pcr.efficiency.sd (default 0.15)" if sd_default else "pcr.efficiency.sd")

    illum = _illuminaHeader(illumina_header, library_size)
    if lay["index"] > 0:
        if illumina_header.get("index") is None: illum["index"] = "ACGTACGT"
        elif len(illum["index"]) != lay["index"] or not re.search(r"^[ACGT]+\Z", illum["index"]): raise stop("illumina.header$index must be the ", lay["index"], " bases (A, C, G, T) of the I1 read for quality.profile ", _sQuote(quality_profile), ".")

    nthreads = _checkNumber(nthreads, "nthreads", 1, 1024, integer=True)
    compress_level = _checkNumber(compress_level, "compress.level", 0, 9, integer=True)

    if not isinstance(molecules, pd.DataFrame) or not _hasNames(molecules.index): raise stop("molecules must have cell barcodes as row names and transcript names as column names.")
    barcodes = list(molecules.index)
    if not all(isinstance(b, str) for b in barcodes) or any(len(b) != lay["bc"] for b in barcodes) or any(not re.search(r"^[ACGT]+\Z", b) for b in barcodes): raise stop("the row names of molecules must be cell barcodes of ", lay["bc"], " bases (A, C, G, T) for quality.profile ", _sQuote(quality_profile), " (protocol ", protocol, ").")
    if len(set(barcodes)) < len(barcodes): raise stop("cell barcodes must be unique.")
    nz = _nonzero(molecules, "molecules")
    if np.any(nz["x"] < 0) or np.any(nz["x"] != np.round(nz["x"])): raise stop("molecules must hold non-negative integer counts.")
    cnt = nz["x"].astype(np.int64)
    keep = cnt > 0
    if not keep.any(): raise stop("molecules has no molecules.")
    if float(cnt[keep].sum()) > 2147483647: raise stop("too many molecules.")
    with rb.suppressMessages():
        tx = list(scanFasta(transcript_file, simplify_transcript_names)["TranscriptID"])
    coln = list(molecules.columns)
    j = rb.match(coln, tx)
    if np.any(j == 0): raise stop(int(np.sum(j == 0)), " column names of molecules are not transcripts of transcript.file (first: ", coln[int(np.flatnonzero(j == 0)[0])], ").")
    mcell = np.repeat(nz["i"][keep] - 1, cnt[keep]).astype(np.int32)
    mtx = np.repeat(j[nz["j"][keep] - 1] - 1, cnt[keep]).astype(np.int32)
    seed = np.floor(runif(2) * 4294967296.0)

    tmpdir = ""
    try:
        if read_order == "global": tmpdir = _bucketDir()
        s = _core.C_simCells({"file": transcript_file, "prefix": output_prefix, "qprof": qprof, "nreads": library_size, "nthreads": nthreads, "level": compress_level, "bc.len": lay["bc"], "umi.len": lay["umi"], "r1.len": read1_length, "r2.len": read2_length, "index.len": lay["index"], "cycles": pcr_cycles, "eta": pcr_efficiency, "eta.a": eta[0], "eta.b": eta[1], "pcr.err": pcr_error_rate, "optical": optical_duplication_rate, "tso.rate": tso_rate, "tso.5prime": tso_5prime, "barcodes": barcodes, "mcell": mcell, "mtx": mtx, "startcum": startcum, "tso": "AAGCAGTGGTATCAACGCAGAGTACAT", "truth": truth_in_read_names, "table": molecule_table, "global": read_order == "global", "tmpdir": tmpdir, "simplify": simplify_transcript_names, "seed": seed, "illum": illum})
    finally:
        if tmpdir: shutil.rmtree(tmpdir, ignore_errors=True)

    v = lambda k: np.atleast_1d(s[k])
    nm_cell = np.bincount(mcell, minlength=len(barcodes)).astype(np.int32)
    nm_tx = np.bincount(mtx, minlength=len(tx)).astype(np.int32)
    cells = pd.DataFrame({"barcode": barcodes, "molecules": nm_cell, "observed": v("obs.cell"), "reads": v("reads.cell")})
    transcripts = pd.DataFrame({"TranscriptID": tx, "molecules": nm_tx, "observed": v("obs.tx"), "reads": v("reads.tx")})
    if optical_duplication_rate > 0:
        cells["optical"] = v("opt.cell")
        transcripts["optical"] = v("opt.tx")
    return RList(cells=cells, transcripts=transcripts, protocol=protocol, library_size=library_size, duplication=1 - int(v("obs.cell").astype(np.int64).sum()) / library_size)
