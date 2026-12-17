"""backgroundSequences.R: a background FASTA (intronic, intergenic and rRNA sequences) for simBulk()."""

import gzip
import os
import re

import numpy as np
import pandas as pd

from . import _rbase as rb
from ._rbase import stop
import platformdirs
from .gencode import _download, _gencodeGTF
from .utils import _openText

_rDNA = {"hg38": dict(id="U13369.1", frm=1, to=13314, name="RNA45S"), "mm39": dict(id="BK000964.3", frm=1, to=13403, name="Rn45s")}


def backgroundSequences(genome_file, output_file, assembly=None, release=None, intronic=0.05, intergenic=0.002, rRNA=0.004, gene_types="protein_coding", segments=2000, segment_length=50000, cache=None):
    """Build the background sequences for intronic, intergenic and rRNA reads.

    Writes the background file that simBulk(background = ) draws intronic, intergenic and rRNA read
    pairs from, as shares of the library, next to the transcript reads. The file depends on the
    genome, the annotation and the shares, not on the expression, so it is built once and reused.

    Parameters
    ----------
    genome_file
        Genome FASTA, plain or gzipped (e.g. GENCODE's GRCh38.primary_assembly.genome.fa.gz). It is
        read one sequence at a time.
    output_file
        The .fa.gz file to write.
    assembly
        "hg38" or "mm39": the GENCODE annotation and the 45S unit.
    release
        GENCODE release of the annotation (e.g. "50" or "M39"), downloaded to cache on first use. It
        should be the release of the transcriptome given to simBulk(), whose transcripts the
        intronic records list.
    intronic
        Shares of library_size drawn from the three sources, each >= 0 and adding up to less than 1.
        They are written in the first line of the file; another mix needs another file.
    intergenic
        Shares of library_size drawn from the three sources, each >= 0 and adding up to less than 1.
        They are written in the first line of the file; another mix needs another file.
    rRNA
        Shares of library_size drawn from the three sources, each >= 0 and adding up to less than 1.
        They are written in the first line of the file; another mix needs another file.
    gene_types
        GENCODE gene types whose gene spans make the intronic records.
    segments
        Number and length of the intergenic segments.
    segment_length
        Number and length of the intergenic segments.
    cache
        Directory of the downloaded annotation and 45S unit.

    Returns
    -------
    output_file, invisibly.

    Details
    -------
    The first line gives the shares, >#shares intronic=0.05 intergenic=0.002 rRNA=0.004. The records
    are:

    intronic
              the gene span (pre-mRNA) of every gene of gene_types, on the gene's strand, named intronic.<gene_id>, with the gene name, location and the comma-separated transcripts of the gene in the header. simBulk() gives a gene intronic reads in proportion to the summed expression of these transcripts times the length of the span.

    intergenic
              segments segments of segment.length bases, evenly spaced over the gaps between genes (of any type) of the primary chromosomes (chr1, chr2, ..., chrX, chrY), on the forward strand, named intergenic.<chr>.<start>. Segments with an N (or another non-ACGT letter) are dropped, so the file can hold fewer. They model genomic DNA: simBulk() draws their fragments from both strands, in proportion to length.

    rRNA
              the 45S pre-rRNA unit (18S, 5.8S, 28S and spacers), which no transcriptome holds and the primary assemblies hold only as partial copies: GenBank U13369.1:1-13314 (human) or BK000964.3:1-13403 (mouse), fetched from NCBI once. The other rRNAs (5S, 5.8S, the mitochondrial 12S and 16S) are transcripts of the GENCODE transcriptome, so their reads come with the expression levels.

    The genome sequences are converted to upper case (soft masking removed).

    The shares are of the read pairs drawn from each source, not of the fragments a classification
    of aligned reads finds: about 56% of the intronic pairs are counted as intronic after alignment
    (the others touch an exon), and transcript reads alone put about 0.7% of the pairs outside
    annotated genes.

    The defaults add some realistic noise rather than reproduce a library: they keep the mix of the
    median source shares of 30 public libraries (intronic 0.13, intergenic 0.005, 45S 0.010; human
    blood, Nextera and brain, mouse NextSeq) and scale it to about 5.6% of the read pairs, of which
    Salmon (with the genome as decoys) maps about 95%. The public libraries ranged from 5 to 18%
    intronic, 0 to 1% intergenic and 0.5 to 4.4% 45S in poly(A) libraries, and 15 to 78% intronic in
    ribosome-depleted brain libraries.

    For GRCh38 and GENCODE v50 the file holds 1.42 Gb of intronic sequence (20,107 genes; all genes
    would be about 2.5 Gb), 77 Mb intergenic (1,539 segments; 461 of the 2,000 contained an N) and
    the 13 kb 45S unit: 422 MB, built in about 6 minutes with a peak of 3.5 GB of memory.

    See Also
    --------
    simFASTQ(), simBulk()

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    cache = os.path.expanduser(platformdirs.user_cache_dir("SIRAT") if cache is None else cache)
    genome_file = os.path.expanduser(genome_file) if isinstance(genome_file, str) else genome_file
    output_file = os.path.expanduser(output_file) if isinstance(output_file, str) else output_file
    assembly = rb.matchArg(assembly, ["hg38", "mm39"])
    sh = {"intronic": intronic, "intergenic": intergenic, "rRNA": rRNA}
    v = [x for x in sh.values() if x is not None]
    if not all(rb.isNumeric(x) and rb.length(x) == 1 for x in v) or len(v) != 3 or np.any(np.isnan(rb.dbl(v))) or np.any(rb.dbl(v) < 0) or rb.sum(rb.dbl(v)) >= 1:
        raise stop("the shares intronic, intergenic and rRNA must be single numbers >= 0 that add up to less than 1")
    if not os.path.exists(genome_file): raise stop("genome.file not found: ", genome_file)
    a = _gtfGenes(_gencodeGTF(assembly, release, cache))
    g = a["genes"]
    g = g[g["type"].isin(np.atleast_1d(gene_types))].reset_index(drop=True)
    g["header"] = ["intronic." + i + " " + nm + " " + c + ":" + str(s) + "-" + str(e) + ":" + st + " " + a["tx"].get(i, "NA") for i, nm, c, s, e, st in zip(g["id"], g["name"], g["chr"], g["start"], g["end"], g["strand"])]
    seg = _intergenicSegments(a["genes"], segments, segment_length)
    r = _rDNA[assembly]
    rdna = _rDNA45S(r, cache)

    n = {"intronic": 0, "intergenic": 0, "dropped": 0}
    with gzip.open(output_file, "wt", newline="\n") as out:
        out.write(">#shares " + " ".join(k + "=" + rb.asCharacter(x) for k, x in sh.items()) + "\n")

        def each(chr_, s):
            def cut(frm, to): return [s[int(f) - 1:int(t)] for f, t in zip(frm, to)]
            k = (g["chr"] == chr_).to_numpy()
            x = cut(g["start"][k], g["end"][k])
            m = (g["strand"][k] == "-").to_numpy()
            x = [_revComp(y) if mm else y for y, mm in zip(x, m)]
            ys = seg["start"][seg["chr"] == chr_].to_numpy()
            y = cut(ys, ys + segment_length - 1)
            ok = np.array([not re.search(r"[^ACGT]", z) for z in y], dtype=bool)
            ys = ys[ok]
            ih = ["intergenic.%s.%d %s:%d-%d" % (chr_, q, chr_, q, q + segment_length - 1) for q in ys]
            heads = list(g["header"][k]) + ih
            seqs = x + [z for z, o in zip(y, ok) if o]
            for hh, ss in zip(heads, seqs): out.write(">" + hh + "\n" + ss + "\n")
            n["intronic"] += sum(len(z) for z in x)
            n["intergenic"] += int(ok.sum()) * segment_length
            n["dropped"] += int((~ok).sum())
        _eachSequence(genome_file, set(g["chr"]) | set(seg["chr"]), each)
        out.write(">rRNA.%s %s %s:%d-%d:+" % (r["id"], r["name"], r["id"], r["frm"], r["to"]) + "\n" + rdna + "\n")
    rb.message("Background: intronic %.1f Mb, intergenic %.1f Mb (%d segments with N dropped), rRNA %.1f kb" % (n["intronic"] / 1e6, n["intergenic"] / 1e6, n["dropped"], len(rdna) / 1e3))
    return output_file


def _attr1(lines, key):
    p = re.compile('.*%s "([^"]+)".*' % key)
    return [p.sub(r"\1", x, count=1) for x in lines]


def _gtfGenes(gtf):
    gl, tl = [], []
    with _openText(gtf) as con:
        for x in con:
            x = x.rstrip("\n")
            if "\tgene\t" in x: gl.append(x)
            if "\ttranscript\t" in x: tl.append(x)
    f = [x.split("\t") for x in gl]
    genes = pd.DataFrame({"id": _attr1(gl, "gene_id"), "name": _attr1(gl, "gene_name"), "type": _attr1(gl, "gene_type"), "chr": [y[0] for y in f], "start": np.array([int(y[3]) for y in f], dtype=np.int64), "end": np.array([int(y[4]) for y in f], dtype=np.int64), "strand": [y[6] for y in f]})
    tx = {}
    for t, gid in zip(_attr1(tl, "transcript_id"), _attr1(tl, "gene_id")): tx.setdefault(gid, []).append(t)
    return dict(genes=genes, tx={k: ",".join(v) for k, v in tx.items()})


def _intergenicSegments(genes, segments, len_):
    genes = genes[[bool(re.search(r"^chr([0-9]+|X|Y)$", c)) for c in genes["chr"]]]
    parts = []
    for c in dict.fromkeys(genes["chr"]):
        x = genes[genes["chr"] == c]
        x = x.iloc[np.argsort(x["start"].to_numpy(), kind="stable")]
        reach = np.maximum.accumulate(x["end"].to_numpy())
        s = reach[:-1] + 1
        e = x["start"].to_numpy()[1:] - 1
        keep = e - s + 1 >= len_
        parts.append(pd.DataFrame({"chr": c, "s": s[keep], "n": (e - s - len_ + 2)[keep]}))
    gaps = pd.concat(parts, ignore_index=True)
    cum = np.cumsum(gaps["n"].to_numpy(dtype=float))
    p = np.floor((np.arange(1, segments + 1) - 0.5) * cum[-1] / segments)
    br = np.concatenate(([0.0], cum))
    i = np.searchsorted(br, p, side="right")
    i[p == br[-1]] = br.size - 1
    return pd.DataFrame({"chr": gaps["chr"].to_numpy()[i - 1], "start": gaps["s"].to_numpy()[i - 1] + (p - br[i - 1]).astype(np.int64)})


def _eachSequence(path, keep, fun):
    name = None
    buf = []

    def done():
        if name is not None and name in keep: fun(name, "".join(buf).upper())
    with _openText(path) as con:
        for y in con:
            y = y.rstrip("\n")
            if y.startswith(">"):
                done()
                m = re.match(r"^>(\S+)", y)
                name = m.group(1) if m else y
                buf = []
            elif name is not None and name in keep:
                buf.append(y)
    done()


def _revComp(x):
    return x.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def _rDNA45S(r, cache):
    f = os.path.join(cache, "%s_%d-%d.fa" % (r["id"], r["frm"], r["to"]))
    if not os.path.exists(f):
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=%s&rettype=fasta&seq_start=%d&seq_stop=%d" % (r["id"], r["frm"], r["to"])
        os.makedirs(cache, exist_ok=True)
        rb.message("Downloading ", url, " ...")
        _download(url, f)
    with open(f) as con:
        x = [l.rstrip("\n") for l in con]
    return "".join(l for l in x if not l.startswith(">")).upper()
