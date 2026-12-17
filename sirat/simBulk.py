"""simBulk.R: paired-end reads of one bulk RNA-seq library."""

import re
import shutil

import numpy as np
import pandas as pd

from . import _core
from . import _rbase as rb
from ._rbase import stop
from ._rstats import runif
from .adapters import _readThrough
from .background import _readBackground
from .fraglen import _complexityForDuplication, _fragmentPresets, _fragWeights, _realisedParams
from .qualityProfile import _getQualityProfile, _profileForC
from .scanFasta import scanFasta
from .utils import _bucketDir, _checkFile, _checkFlag, _checkNumber, _checkPrefix, _pcrBeta

_gcPresets = {"mild": [0.47] * 6 + [0.74, 0.81, 0.91, 0.92, 0.92, 0.97, 1, 0.92, 0.83, 0.77] + [0.61] * 5, "strong": [0.12] * 6 + [0.25, 0.54, 0.9, 0.99, 1, 0.94, 0.81, 0.62, 0.41, 0.27, 0.21] + [0.06] * 4}


def simBulk(transcript_file, expression_levels, output_prefix, library_size=1e5, quality_profile="novaseqx-150", simulate_sequencing_error=True, strandedness=0, fragment_length=None, fragment_length_min=20, fragment_length_max=None, fragment_length_mean=None, fragment_length_sd=None, fragment_length_family=None, degradation_rate=0, gc_bias=None, duplication_rate=None, pcr_cycles=12, pcr_efficiency=0.8, pcr_efficiency_sd=0, pcr_error_rate=0, umi_length=0, umi_location=None, umi_spacer="", optical_duplication_rate=0, adapter_dimer_rate=0, adapter=None, background=None, read_names=None, illumina_header=None, truth_in_read_names=False, simplify_transcript_names=False, read_order=None, molecule_table=False, compress_level=1, nthreads=1):
    r"""Generate Simulated Paired-End Reads from a Set of Transcripts.

    simBulk generates simulated paired-end RNA-seq reads, in two gzipped FASTQ files (R1 and R2),
    from a set of transcript sequences with given expression levels. The argument names follow
    simReads in the Rsubread package; the model and the engine are this package's own.

    Parameters
    ----------
    transcript_file
        character string giving the name of a FASTA or gzipped FASTA file of transcript sequences.
        Transcript names must be unique. Lines may have any length. Bases are read in upper case, U
        as T and any other letter than A, C, G, T, N (IUPAC codes) as N; characters that are not
        letters, such as gaps, are dropped.
    expression_levels
        numeric vector of relative expression levels, one per transcript in the order of
        transcript_file, or named by the transcript names of transcript_file in any order (the file
        is then read once more to match them). Missing values are set to zero; negative values are
        not allowed and at least one value must be positive. These are the expression levels of one
        sample, including its biological variation: simBulk adds only technical variation, so
        replicates should be simulated from different expression vectors.
    output_prefix
        character string giving the directory and the start of the names of the output files:
        <output_prefix>_R1.fastq.gz and <output_prefix>_R2.fastq.gz, and <output_prefix>_I1.fastq.gz
        for UMIs in an index read and <output_prefix>_molecules.tsv.gz for the molecule table. For
        example, "sim/sample1" writes sim/sample1_R1.fastq.gz. The directory must exist; existing
        files are overwritten. The files are written as <name>.<pid>.part (<pid>: the process id)
        and renamed one by one when the run is complete, so a run that fails or is interrupted
        leaves earlier files of the same names unchanged; only a failure of the renaming itself (for
        example a file locked by another program) can leave some files replaced and others not. Do
        not run two simulations with the same output names at the same time.
    library_size
        number of read pairs (fragments) to generate, at most 999,999,999.
    quality_profile
        a built-in quality profile, "novaseqx-150" (NovaSeq X, 2 x 150 bp, TruSeq adapter, the
        default), "novaseqx-150-nextera" (NovaSeq X, 2 x 150 bp, Nextera adapter), "novaseqx-100"
        (NovaSeq X, 2 x 100 bp, TruSeq adapter), "novaseq6000-100" (NovaSeq 6000, 2 x 100 bp, TruSeq
        adapter), "nextseq2000-66" (NextSeq 1000/2000, 2 x 66 bp, TruSeq adapter) or "nextseq500-81"
        (NextSeq 500, 2 x 81 bp, TruSeq adapter), or a profile object from getQualityProfile or
        estimateQualityProfile; the droplet profiles of simCells are not accepted. The profile fixes
        the read length and, unless adapter replaces it, the adapter. See Details.
    simulate_sequencing_error
        logical; if True, quality strings and substitution errors are simulated from
        quality_profile; if False, reads have no errors and every quality is H.
    strandedness
        a number s in [-1, 1]: R1 comes from the transcript (sense) strand with probability (1 +
        s)/2 and from the opposite strand otherwise, so 1 is a stranded library with R1 sense
        (featureCounts strandSpecific = 1, Salmon ISF), -1 an inversely stranded library such as
        dUTP (featureCounts 2, Salmon ISR), and 0 an unstranded library. Values in between give a
        fraction (1 - |s|)/2 of read pairs in the wrong orientation. R2 always comes from the strand
        opposite to R1. See Details for library molecules.
    fragment_length
        preset of the fragment-length distribution: "short" (the default; mean 180, standard
        deviation 70, at most 500), "medium" (250, 85, at most 1000) or "long" (300, 105, at most
        1000). See Details.
    fragment_length_min
        minimum fragment length, at least 1. Fragments shorter than the reads give reads that run
        into the adapter (see Details).
    fragment_length_max
        maximum fragment length. None (the default) takes the maximum of the fragment_length preset.
    fragment_length_mean
        mean of the simulated fragment lengths. The parameters of the log-normal or gamma
        distribution are solved numerically so that the discretised and truncated distribution on
        [fragment_length_min, fragment_length_max] has mean fragment_length_mean and standard
        deviation fragment_length_sd, as measured in real data. These are the moments of the
        simulated lengths when the transcripts are longer than fragment_length_max; fragments of
        shorter transcripts are redrawn below their transcript length (see Details), which lowers
        the mean of the library slightly. An error reports the closest achievable values if no
        distribution of the chosen family on [fragment_length_min, fragment_length_max] has these
        moments. None (the default) takes the mean of the fragment_length preset.
    fragment_length_sd
        standard deviation of the simulated fragment lengths, in the same sense as
        fragment_length_mean. None (the default) takes the standard deviation of the fragment_length
        preset.
    fragment_length_family
        shape of the fragment-length distribution: "lognormal" (the default) or "gamma". In six
        human paired-end libraries the log-normal fitted the observed lengths clearly better than
        the gamma.
    degradation_rate
        RNA degradation rate delta per kb (0, the default, means none). A fragment whose start is d
        bases from the 3' end of its transcript is kept with weight e^{-delta d/1000}, so coverage
        rises towards the 3' end. Six human poly(A) libraries with good RNA gave about 0.04 to 0.06;
        degraded RNA has larger values. At most 100, and degradation_rate * fragment_length_min at
        most 700000 (otherwise even the shortest fragments are kept with weight below e^{-700}).
    gc_bias
        None (the default, no GC bias), a preset, "mild" or "strong", or 21 positive weights for
        fragments with GC content 0, 0.05, ..., 1, interpolated linearly in between; only their
        ratios matter. See Details.
    duplication_rate
        expected fraction of read pairs that are duplicates, 1 - D/N with D the number of distinct
        molecules read. The library complexity (number of unique molecules before PCR) that gives
        this rate under the PCR settings is computed, PCR amplification is simulated and the
        library_size read pairs are drawn from the amplified molecules, so molecules can be read
        more than once. If not given (the default), every read pair comes from its own molecule.
    pcr_cycles
        number of PCR cycles (0 to 30). Like pcr_efficiency, pcr_efficiency_sd and pcr_error_rate,
        it is used only with duplication_rate: without it there is no PCR.
    pcr_efficiency
        probability that a copy is duplicated in a PCR cycle; the mean efficiency if
        pcr_efficiency_sd > 0.
    pcr_efficiency_sd
        standard deviation of the PCR efficiency between molecules; if positive, each molecule's
        efficiency is drawn from a Beta distribution with this mean and standard deviation.
    pcr_error_rate
        probability that a base is substituted when a copy is made in PCR; errors are inherited by
        later copies, in the fragment and in the UMI.
    umi_length
        length of the unique molecular identifier (0 to 32); 0 means no UMI. Each molecule gets a
        random UMI before PCR, so its duplicates share it.
    umi_location
        where the UMI is written: "I1", a separate index read file <output_prefix>_I1.fastq.gz; "R1"
        or "R2", inline at the start of that read, followed by umi_spacer and then the insert, so
        the read length stays that of the profile; "header", appended to the read name as _<UMI>,
        the format written by umi_tools extract. UMIs in the index read and the header carry
        sequencing errors drawn like those of the reads.
    umi_spacer
        bases (A, C, G, T, N) written after an inline UMI.
    optical_duplication_rate
        expected fraction of read pairs that are optical duplicates (0 to 0.5; default 0). Each read
        pair is, with this probability, a copy of the cluster just before it, written in the
        neighbouring well; see Details.
    adapter_dimer_rate
        fraction of read pairs that are adapter dimers, with no insert (0 to 0.5; default 0). Five
        NovaSeq X libraries had 0.008 to 0.027.
    adapter
        the adapter of the read-through of short inserts and of adapter dimers: "profile" (the
        default), the adapter of quality_profile; "truseq" or "nextera" replaces it, for any
        profile.
    background
        None (the default: reads from the transcripts only), or the path of a background FASTA file
        (plain or gzipped) from which a part of the read pairs is drawn: intronic, intergenic and
        rRNA fragments, with the shares given in the file (see Details). backgroundSequences()
        builds such a file from a genome and a GTF.
    read_names
        "simple" (the default) for names R<number>, or "illumina" for Illumina (Casava 1.8) names
        with lane, tile and well coordinates; see Details.
    illumina_header
        list of settings for Illumina names, with any of instrument (default "SIRAT"), run (1),
        flowcell ("FC00001"), index ("1"; the sample index written in the comment, e.g.
        "ACGTACGT+TTGCAAGC") and lanes (1, at most 8).
    truth_in_read_names
        logical; if True, the true transcript and position of each read are written into its name.
    simplify_transcript_names
        logical; if True, transcript names are cut at the first space, tab or |. Trailing spaces and
        tabs are always removed from names.
    read_order
        "chunk" (default) shuffles the read pairs within chunks of about 16384 read pairs, which is
        fast but keeps the duplicates of a molecule close together in the files; "global" shuffles
        all read pairs through temporary files in tempdir(), so that any part of the files is a
        random subsample; its memory use does not grow with the library size, but it takes longer
        and needs temporary disk space about the size of the uncompressed reads. "global" always
        simulates library molecules (see Details), so it gives the same read pairs as "chunk" when
        molecules are simulated anyway; otherwise its read pairs follow the same distribution but
        are not the same.
    molecule_table
        logical; if True, writes <output_prefix>_molecules.tsv.gz with one row per molecule (see
        Value).
    compress_level
        gzip compression level from 0 (no compression) to 9. Level 1 (the default) is several times
        faster than the usual gzip level 6 and gives slightly larger files; most of the run time is
        compression.
    nthreads
        number of threads, reduced to the number of processors and to the OpenMP thread limit
        (environment variable OMP_THREAD_LIMIT) when larger. Without OpenMP, one thread is used. The
        output does not depend on nthreads.

    Returns
    -------
    Writes <output_prefix>_R1.fastq.gz and <output_prefix>_R2.fastq.gz. Returns a data frame with
    columns TranscriptID, Length and NReads, the number of read pairs simulated from each
    transcript, and, when degradation_rate or gc_bias is used, EffectiveLength, the bias-weighted
    effective length, and, when optical_duplication_rate > 0, NOptical, the number of read pairs
    that are optical copies (an optical copy of an adapter dimer is counted as a dimer). The
    attribute "adapter.dimers" gives the number of adapter-dimer read pairs. When molecules are
    simulated, it also has NMolecules, the number of molecules of each transcript in the library,
    and NObserved, the number of them read at least once, and the attribute "library.complexity",
    the number of molecules C in the library (library_size when duplication_rate is not given). With
    umi_location = "I1", <output_prefix>_I1.fastq.gz holds the UMI reads. With molecule_table =
    True, <output_prefix>_molecules.tsv.gz has the columns molecule, transcript, start, length,
    strand (+ or - for a strand-marked molecule whose R1 is always sense or antisense, . for an
    unmarked molecule), umi, efficiency, copies (after PCR), types (sequence variants created by PCR
    errors) and reads, and, with optical duplicates, optical (how many of the reads are optical
    copies). With background, the attribute "background" is a data frame with one row per background
    record: ID, source, Length, NReads and, as for the transcripts, NOptical, NMolecules and
    NObserved. The FASTA file is read once, or twice when expression_levels is named (the background
    file twice: its headers, then its sequences).

    Details
    -------
    The method is described in detail in the accompanying report. For each fragment, independently:

            * a transcript is drawn with probability proportional to e_i \tilde L_i, where e_i is the expression level and \tilde L_i = L_i - E(F \mid F <= \min(L_i, M)) + 1 is the effective length: the transcript length minus the mean length of the fragments that fit in it, plus 1, as in RSEM, kallisto and Salmon. Counts divided by \tilde L_i therefore estimate the expression levels. The fragment counts are multinomial, and transcripts shorter than m = fragment_length_min get no reads;

            * the fragment length is drawn from a log-normal (default) or gamma distribution with the given mean and standard deviation, discretised and truncated to [fragment_length_min, fragment_length_max]; a fragment longer than its transcript is redrawn from the distribution truncated at the transcript length. Real libraries are often more right-skewed than a gamma distribution with the same mean and standard deviation can be, and somewhat more than a log-normal, which is therefore the default;

            * the start position is uniform on 1, ..., L - F + 1, so every position of the transcript can start or end a fragment with the same probability;

            * R1 and R2 are taken from the two ends of the fragment, in opposite orientations; reverse-strand reads are reverse complemented;

            * with sequencing errors, each read gets a quality string from the quality profile, and bases are replaced with the error probability of their cycle and quality (see below).

    Fragment length is a property of the library preparation, not of the sequencer, so it is set
    apart from the quality profile. The presets of fragment_length come from the fragment-length
    distributions that Salmon estimated from adapter-trimmed reads of ten RNA-seq datasets (human
    and mouse; NextSeq 500, NextSeq 2000, NovaSeq 6000 and NovaSeq X), whose library means fall into
    three groups: "short" (means 176 to 208 in four datasets; about 40% of the inserts shorter than
    150 bp), "medium" (239 to 267, three datasets) and "long" (290 to 304, three datasets, with a
    few percent of fragments longer than 500). A given fragment_length_mean, fragment_length_sd or
    fragment_length_max replaces only its own part of the preset.

    Fragments are drawn independently, so the reads are in random order and the first reads of a
    file are a random subsample.

    Random numbers come from the xoshiro256** generator (Blackman and Vigna), seeded from R's random
    number stream, so set.seed makes the output reproducible. Fragments are processed in chunks of
    16384; chunk c uses its own stream (the seeded state advanced by c jumps of 2^{128} steps).
    Chunks are simulated and compressed in parallel with OpenMP and written in order, each as a
    separate gzip member; files made of several gzip members are valid gzip files. For the same
    seed, the files and the counts are identical for any nthreads.

    _Quality strings and sequencing errors._ Quality strings come from a quality profile: each read
    pair belongs to a class of clusters of similar quality, drawn from the class frequencies, and
    within the class the quality values along R1 and along R2 follow first-order Markov chains, with
    a distribution for the first cycle and a transition matrix for each later cycle. The shared
    class makes good and poor clusters persist along a read and between mates, as in real data. Each
    base is then substituted with the error probability of its quality value and cycle; for the
    built-in profiles these probabilities were calibrated against the genome rather than taken from
    the nominal 10^{-Q/10}, and the new base comes from a substitution matrix per mate. A UMI read
    uses the R1 chain of the read pair's class. The built-in profiles were estimated from public
    read pairs, equally from each source: "novaseqx-150" from six human whole-blood poly-A RNA-seq
    libraries of three NovaSeq X runs (BioProject PRJNA1463078; quality values Q2, 12, 24, 40),
    "novaseqx-150-nextera" from six human Nextera RNA-seq libraries of one NovaSeq X run (BioProject
    PRJNA1142858; the same quality values), "novaseqx-100" from six human RNA-seq libraries of two
    NovaSeq X runs and "novaseq6000-100" from six libraries of three NovaSeq 6000 runs of the same
    study, BioProject PRJNA1391459 (Q2, 12, 24, 40 and Q2, 11, 25, 37), "nextseq2000-66" from six
    mouse RNA-seq libraries of two NextSeq 2000 runs (BioProjects PRJNA1211682 and PRJNA1016038; Q2,
    12, 26, 34, the standard NextSeq 2000 quality table) and "nextseq500-81" from six human NextSeq
    500 libraries of GEO series GSE172421 (Q2, 14, 21, 27, 32, 36). Their error rates were measured
    on reads aligned to the genome (GRCh38 or GRCm39) at positions that are not variants, and
    corrected for the errors that alignment hides (by simulating, aligning and measuring again);
    high-quality values err two to five times more often than their nominal rate.

    _Coverage bias._ With degradation_rate or gc_bias, the start of a fragment of length f is drawn
    with probability proportional to w(s, f) = e^{-delta d}\,w_{GC}, where d is the distance from
    the start to the 3' end and w_{GC} the weight of the fragment's GC content; the fragment length
    keeps its distribution. The presets of gc_bias were measured on 30 public libraries (six per
    dataset) as the ratio of observed fragments to those expected under uniform starts, from
    uniquely mapped fragments on single-isoform protein-coding transcripts: "mild", the median of
    four datasets (blood and Nextera NovaSeq X, mouse NextSeq 2000, brain NovaSeq 6000), is nearly
    flat between GC 0.35 and 0.7 (weights 0.81 to 1) and falls to 0.47 at low and 0.61 at high GC;
    "strong", from brain libraries on the NovaSeq X, peaks at GC 0.5 and falls to 0.25 at GC 0.3 and
    0.41 at 0.7. The same study on the NovaSeq 6000 gave a mild curve, so GC bias belongs to the
    library, not to the quality profile. Transcripts are then chosen in proportion to the expression
    level times the effective length sum_f g(f \mid f <= L) sum_s w(s, f), which equals the usual
    effective length without bias. Degradation therefore gives long transcripts fewer reads per
    base. Degradation starts are drawn exactly; the GC weight is applied by rejection. With GC
    weights, the effective length is computed exactly at one fragment length per block of ten and
    scaled within the block. Both options apply to library molecules as well. The 3' bias they
    produce is a smooth function of position; a drop in coverage along long 3' UTRs, from shorter 3'
    UTRs being used than annotated, should be simulated through the transcript sequences instead.

    _Library molecules, PCR and UMIs._ If duplication_rate, a UMI, the molecule table or the global
    read order is requested, the library is simulated molecule by molecule. C molecules are drawn as
    above; each gets a UMI; in each of the pcr_cycles cycles, every copy of molecule j is duplicated
    with probability eta_j, and each base of a new copy is substituted with probability
    pcr_error_rate. The library_size read pairs are then drawn from all copies, so molecule j is
    read in proportion to its number of copies. With strandedness s, a molecule is strand-marked
    with probability |s|, and then all its read pairs have R1 sense (s > 0) or antisense (s < 0), as
    in an intact stranded library; otherwise each of its read pairs gets its own random orientation,
    as when both strands of a fragment are amplified. Each read pair is still sense with probability
    (1 + s)/2. Each read pair gets its own quality strings and sequencing errors. The expected
    number of copies is (1+eta)^c, and the expected duplication rate is 1 - E(D)/N with E(D) = sum_j
    \{1 - (1 - x_j)^N\}, x_j the share of copies of molecule j; it is about N/(2C) when N is much
    smaller than C, and larger when the efficiency varies. The output does not depend on nthreads.

    Read names are R followed by a 9-digit read number starting from 0. With truth_in_read_names =
    True they are followed by the transcript name, the 1-based leftmost positions of the insert
    parts of R1 and R2 and the fragment length, separated by colons; when molecules are simulated,
    :m and the molecule number follow. For an inline UMI the positions are those of the insert part
    of the read. Adapter dimers have the transcript name dimer and fragment length 0. With
    read_names = "illumina", they have the Illumina form
    @<instrument>:<run>:<flowcell>:<lane>:<tile>:<x>:<y> <read>:N:0:<index>, with read 1, 2 and 3
    for R1, R2 and I1. The coordinates are a one-to-one function of the position of the read pair in
    the files, so names are unique: read pairs fill the lanes in order, in parts that differ by at
    most one read pair, each lane uses up to 624 tiles (numbered 1101 to 2478, as on a NovaSeq flow
    cell) with at most 1000 read pairs per tile (more when all 624 are used), and each tile fills a
    hexagonal grid of wells row by row, with x in about 1000-32000 and y in about 1000-37000. The
    order of molecules in the files is still random, so a molecule's position on the flow cell is
    random. The truth requested by truth_in_read_names is then written after the comment, as
    tx=<transcript>;p1=<R1 position>;p2=<R2 position>;f=<fragment length> and ;m=<molecule>, so that
    tools such as Picard can still read the tile and coordinates from the name; a UMI with
    umi_location = "header" is appended to the name as _<UMI>, as by umi_tools extract.

    _Short inserts and adapters._ A fragment shorter than the read fills only the start of each
    read: R1 and R2 hold the F bases from their ends of the fragment, as for longer fragments, and
    then read on into the adapter. The adapter is the adapter element of the quality profile, or the
    one given by the argument adapter: "nextera" (tagmentation libraries), "truseq" (ligation
    libraries), or, in a profile object, a list of two read-through templates r1 and r2 with the
    placeholders {i7} and {i5} for the indexes. The read-through is the adapter, the index, and the
    following adapter bases, then G, which two-colour instruments report when there is no signal.
    For "nextera" it is CTGTCTCTTATACACATCTCCGAGCCCACGAGAC, i7 and ATCT in R1, and
    CTGTCTCTTATACACATCTGACGCTGCCGACGA, i5, GTGTAGATCTCGGTGGTCGCCGTATCATT and AAAAA in R2, as
    observed in NovaSeq X reads; for "truseq" it is AGATCGGAAGAGCACACGTCTGAACTCCAGTCAC, i7 and
    ATCTCGTATGCCGTCTTCTGCTTG in R1, and AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGT, then i5 and GTGT when
    there is an i5, and AGATCTCGGTGGTCGCCGTATCATT in R2. The indexes are those of
    illumina_header$index when it is given as sequences ("<i7>" or "<i7>+<i5>"), otherwise example
    indexes. With an inline UMI, the UMI and spacer come first, then the insert part and the read-
    through. An adapter dimer has no insert: both reads are read-through. Dimers belong to no
    transcript and are counted in the attribute "adapter.dimers" of the result; with library
    molecules they replace reads of molecules, like optical copies. Adapter and poly-G bases get
    qualities and errors from the quality profile like any other base.

    _Optical duplicates._ On patterned flow cells a template can also seed a neighbouring well, and
    the sequencer reports the copy as a separate cluster. With optical_duplication_rate omega > 0,
    each read pair after the first of a chunk is, with probability omega, such a copy of the read
    pair just before it: the same fragment (or molecule and PCR sequence type) in the same
    orientation, and for an adapter dimer the same UMI, with its own quality strings and sequencing
    errors. A copy replaces the read pair that would have been drawn for its position, so
    library_size stays the number of clusters, and the number of copies of a source cluster is
    geometric with mean omega/(1-omega). Copies are written right after their source in both read
    orders, so with read_names = "illumina" they lie in the neighbouring well of the same tile
    (wells are filled in snake order), well within the distance used by Picard MarkDuplicates for
    patterned flow cells; only copies that cross a tile or lane boundary do not. With
    truth_in_read_names, copies are marked by ;opt=1 in the comment of Illumina names.

    _Background reads._ Real libraries also hold reads from outside the mature transcripts: intronic
    reads from unspliced pre-mRNA, intergenic reads from genomic DNA and unannotated transcription,
    and rRNA reads. They are off by default; with background, they are drawn from a background FASTA
    file whose first line gives their shares of library_size, and whose records are named by their
    source:

    >#shares intronic=0.05 intergenic=0.002 rRNA=0.004 >intronic.ENSG00000186529.15 CYP4F3
    chr19:15640795-15662825:+ ENST00000221307.13,ENST00000585846.5 >intergenic.chr19.15662826
    chr19:15662826-15712825 >rRNA.U13369.1 RNA45S U13369.1:1-13314:+

    Each record is the sequence of its source: the pre-mRNA (gene span) of a gene, a segment between
    genes, an rRNA. The shares must be at least 0 and add up to less than 1; the transcripts give
    the remaining read pairs, so expression_levels keep their meaning for them. Within a source, a
    record is drawn in proportion to its weight times its effective length: an intronic record
    weighs the summed expression of the transcripts listed as the last word of its header (matched
    to the first field of the transcript names, versions ignored), so that a gene that is not
    expressed gives no intronic reads; intergenic and rRNA records weigh 1. Intronic and rRNA
    fragments follow strandedness, as RNA does; intergenic fragments take either strand with equal
    probability, as DNA does. Everything else (fragment lengths, short inserts and adapters,
    coverage bias, qualities and errors, library molecules, PCR, UMIs, optical copies, read names
    and order) is as for the transcripts. With truth_in_read_names, the transcript field of a
    background read is the record name (the first word of its header), and the positions are on the
    record. The shares are of the read pairs drawn from each source; after alignment, about 56% of
    the intronic pairs are counted as intronic (the others touch an exon). In 30 public libraries,
    the source shares were 5 to 18% intronic, 0 to 1% intergenic and 0.5 to 4.4% 45S rRNA in poly(A)
    libraries, and up to 78% intronic in rRNA-depleted total-RNA libraries; intronic reads were 87
    to 98% sense in stranded libraries, and intergenic reads took both strands equally. The defaults
    of backgroundSequences() (5.6% in all) add realistic noise rather than reproduce a library:
    Salmon maps about 95% of such a library.

    See Also
    --------
    scanFasta

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    if illumina_header is None: illumina_header = {}
    transcript_file = _checkFile(transcript_file, "transcript.file")
    output_prefix = _checkPrefix(output_prefix)
    for a, v in [("simulate.sequencing.error", simulate_sequencing_error), ("truth.in.read.names", truth_in_read_names), ("simplify.transcript.names", simplify_transcript_names), ("molecule.table", molecule_table)]: _checkFlag(v, a)

    if not rb.isNumeric(expression_levels): raise stop("expression.levels must be a numeric vector.")
    names = list(expression_levels.index) if isinstance(expression_levels, pd.Series) and not isinstance(expression_levels.index, pd.RangeIndex) else None
    expression_levels = rb.dbl(expression_levels)
    expression_levels[np.isnan(expression_levels)] = 0
    if np.any(~np.isfinite(expression_levels)) or np.any(expression_levels < 0): raise stop("expression.levels must be finite and not negative.")
    if np.all(expression_levels == 0): raise stop("expression.levels are all zero.")
    if names is not None:
        with rb.suppressMessages():
            tx = list(scanFasta(transcript_file, simplify_transcript_names)["TranscriptID"])
        if len(tx) != len(expression_levels) or set(tx) != set(names): raise stop("The names of expression.levels must be the transcript names of transcript.file.")
        expression_levels = expression_levels[rb.match(tx, names) - 1]
    library_size = _checkNumber(library_size, "library.size", 1, 999999999, integer=True)

    qp = _getQualityProfile(quality_profile).copy()
    adapter = rb.matchArg(adapter, ["profile", "truseq", "nextera"])
    if adapter != "profile": qp.adapter = adapter
    if qp.get("protocol") is not None: raise stop("quality.profile ", "‘" + qp.name + "’", " is a droplet profile (protocol ", qp.protocol, "); use it with simCells().")
    read_length = qp.length
    qprof = _profileForC(qp) if rb.isTRUE(simulate_sequencing_error) else None
    strandedness = _checkNumber(strandedness, "strandedness", -1, 1)

    fragment_length_min = _checkNumber(fragment_length_min, "fragment.length.min", 1, 1e6, integer=True)
    pre = _fragmentPresets[rb.matchArg(fragment_length, ["short", "medium", "long"])]
    if fragment_length_max is None: fragment_length_max = pre["max"]
    if fragment_length_mean is None: fragment_length_mean = pre["mean"]
    if fragment_length_sd is None: fragment_length_sd = pre["sd"]
    fragment_length_max = _checkNumber(fragment_length_max, "fragment.length.max", fragment_length_min, 1e6, integer=True)
    fragment_length_mean = _checkNumber(fragment_length_mean, "fragment.length.mean", 1, np.inf)
    fragment_length_sd = _checkNumber(fragment_length_sd, "fragment.length.sd", 0, np.inf)
    if fragment_length_sd == 0: raise stop("fragment.length.sd must be positive.")
    fragment_length_family = rb.matchArg(fragment_length_family, ["lognormal", "gamma"])
    g = _realisedParams(fragment_length_family, fragment_length_mean, fragment_length_sd, fragment_length_min, fragment_length_max)
    fragment_length_mean = g[0]
    fragment_length_sd = g[1]
    wlen = None
    if fragment_length_family == "lognormal": wlen = _fragWeights("lognormal", fragment_length_mean, fragment_length_sd, fragment_length_min, fragment_length_max)

    degradation_rate = _checkNumber(degradation_rate, "degradation.rate", 0, 100)
    if degradation_rate / 1000 * fragment_length_min > 700: raise stop("degradation.rate x fragment.length.min is too large: with ", degradation_rate, " per kb, a fragment of ", fragment_length_min, " bases or more is captured with probability below exp(-700). Lower degradation.rate or fragment.length.min (their product, per kb, must be at most 700000).")
    if gc_bias is not None:
        if isinstance(gc_bias, str):
            if gc_bias not in _gcPresets: raise stop("gc.bias must be NULL, \"mild\", \"strong\" or 21 positive weights for GC = 0, 0.05, ..., 1.")
            gc_bias = _gcPresets[gc_bias]
        if not rb.isNumeric(gc_bias) or rb.length(gc_bias) != 21 or np.any(~np.isfinite(rb.dbl(gc_bias))) or np.any(rb.dbl(gc_bias) <= 0): raise stop("gc.bias must be 21 positive weights for GC = 0, 0.05, ..., 1.")
        gc_bias = rb.dbl(gc_bias) / np.max(rb.dbl(gc_bias))

    read_names = rb.matchArg(read_names, ["simple", "illumina"])
    illum = _illuminaHeader(illumina_header, library_size) if read_names == "illumina" else None

    rt = _readThrough(qp.adapter, illum["index"] if illum is not None else None)
    adapter_dimer_rate = _checkNumber(adapter_dimer_rate, "adapter.dimer.rate", 0, 0.5)
    optical_duplication_rate = _checkNumber(optical_duplication_rate, "optical.duplication.rate", 0, 0.5)

    umi_location = rb.matchArg(umi_location, ["I1", "R1", "R2", "header"])
    read_order = rb.matchArg(read_order, ["chunk", "global"])
    umi_length = _checkNumber(umi_length, "umi.length", 0, 32, integer=True)
    if not isinstance(umi_spacer, str) or not re.search(r"^[ACGTN]*\Z", umi_spacer): raise stop("umi.spacer must be a string of A, C, G, T or N.")
    if umi_length == 0 and len(umi_spacer) > 0: raise stop("umi.spacer needs a UMI (umi.length > 0).")
    pcr_cycles = _checkNumber(pcr_cycles, "pcr.cycles", 0, 30, integer=True)
    pcr_efficiency = _checkNumber(pcr_efficiency, "pcr.efficiency", 0, 1)
    if pcr_efficiency == 0: raise stop("pcr.efficiency must be positive.")
    pcr_efficiency_sd = _checkNumber(pcr_efficiency_sd, "pcr.efficiency.sd", 0, 1)
    pcr_error_rate = _checkNumber(pcr_error_rate, "pcr.error.rate", 0, 0.1)
    eta = _pcrBeta(pcr_efficiency, pcr_efficiency_sd, "pcr.efficiency.sd")
    if umi_length > 0 and umi_location in ("R1", "R2") and read_length - umi_length - len(umi_spacer) < 1: raise stop("The read is too short to hold the inline UMI and spacer.")
    mol = None
    try:
        if duplication_rate is not None or umi_length > 0 or molecule_table or read_order == "global":
            complexity = 0.0
            if duplication_rate is not None:
                duplication_rate = _checkNumber(duplication_rate, "duplication.rate", 0, 1)
                if duplication_rate == 0 or duplication_rate == 1: raise stop("duplication.rate must be strictly between 0 and 1.")
                complexity = float(np.round(_complexityForDuplication(duplication_rate, library_size, pcr_cycles, pcr_efficiency, eta[0], eta[1])))
            mol = {"complexity": complexity, "cycles": pcr_cycles, "eta": pcr_efficiency, "eta.a": eta[0], "eta.b": eta[1], "pcr.err": pcr_error_rate, "umi.len": umi_length, "umi.loc": ["I1", "R1", "R2", "header"].index(umi_location), "spacer": umi_spacer, "global": read_order == "global", "table": molecule_table, "tmpdir": ""}
            if read_order == "global":
                mol["tmpdir"] = _bucketDir()

        bg = None if background is None else _readBackground(background, transcript_file, expression_levels)

        nthreads = _checkNumber(nthreads, "nthreads", 1, 1024, integer=True)
        compress_level = _checkNumber(compress_level, "compress.level", 0, 9, integer=True)

        seed = np.floor(runif(2) * 4294967296.0)

        s = _core.C_simBulk({"file": transcript_file, "expr": expression_levels.astype(float), "prefix": output_prefix, "qprof": qprof, "read.length": read_length, "fmin": fragment_length_min, "fmax": fragment_length_max, "fmean": fragment_length_mean, "fsd": fragment_length_sd, "wlen": wlen, "simplify": rb.isTRUE(simplify_transcript_names), "truth": rb.isTRUE(truth_in_read_names), "strand": strandedness, "nfrag": library_size, "nthreads": nthreads, "seed": seed, "level": compress_level, "degr": degradation_rate / 1000, "gcw": gc_bias, "illum": illum, "optical": optical_duplication_rate, "rt": rt, "dimer": adapter_dimer_rate, "mol": mol, "bg": None if bg is None else {k: bg[k] for k in ("file", "weight", "group", "share")}})
    finally:
        if mol is not None and mol["tmpdir"]: shutil.rmtree(mol["tmpdir"], ignore_errors=True)

    name = list(np.atleast_1d(s["name"]))
    nt = len(name) - (0 if bg is None else len(bg["id"]))
    v = lambda k: np.atleast_1d(s[k])
    tx = slice(0, nt)
    first, nreads = v("first")[tx], v("nreads")[tx]
    total_dup = int(pd.Series(first[nreads > 0]).duplicated().sum())
    if total_dup: rb.warn(total_dup, " expressed transcripts have the same sequence as another expressed transcript; scanFasta() lists them.")

    res = pd.DataFrame({"TranscriptID": name[tx], "Length": v("length")[tx], "NReads": nreads})
    if degradation_rate > 0 or gc_bias is not None: res["EffectiveLength"] = v("efflen")[tx]
    if optical_duplication_rate > 0: res["NOptical"] = v("noptical")[tx]
    res.attrs["adapter.dimers"] = s["ndimer"]
    if mol is not None:
        res["NMolecules"] = v("nmolecules")[tx]
        res["NObserved"] = v("nobserved")[tx]
        res.attrs["library.complexity"] = complexity if complexity > 0 else library_size
    if bg is not None:
        b = slice(nt, len(name))
        bres = pd.DataFrame({"ID": bg["id"], "source": bg["source"], "Length": bg["length"], "NReads": v("nreads")[b]})
        if optical_duplication_rate > 0: bres["NOptical"] = v("noptical")[b]
        if mol is not None:
            bres["NMolecules"] = v("nmolecules")[b]
            bres["NObserved"] = v("nobserved")[b]
        res.attrs["background"] = bres
    return res


def _illuminaHeader(h, library_size):
    fields = ["instrument", "run", "flowcell", "index", "lanes"]
    if not isinstance(h, dict) or not all(k in fields for k in h): raise stop("illumina.header must be a list with elements among instrument, run, flowcell, index and lanes.")
    h = {**dict(instrument="SIRAT", run=1, flowcell="FC00001", index="1", lanes=1), **h}
    pattern = dict(instrument=r"^[A-Za-z0-9_-]{1,50}\Z", flowcell=r"^[A-Za-z0-9_-]{1,50}\Z", index=r"^[A-Za-z0-9+]{1,50}\Z")
    allowed = dict(instrument="letters, digits, '_' or '-'", flowcell="letters, digits, '_' or '-'", index="letters, digits or '+'")
    for k in pattern:
        if not isinstance(h[k], str) or not re.search(pattern[k], h[k]): raise stop("illumina.header$", k, " must be 1-50 ", allowed[k], ".")
    h["run"] = _checkNumber(h["run"], "illumina.header$run", 1, 2147483647, integer=True)
    h["lanes"] = _checkNumber(h["lanes"], "illumina.header$lanes", 1, 8, integer=True)
    if h["lanes"] > library_size: raise stop("illumina.header$lanes cannot exceed library.size.")
    return {k: h[k] for k in fields}
