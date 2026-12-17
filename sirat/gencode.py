"""gencode.R: FASTA header fields and GENCODE GTF transcript tables."""

import gzip
import os
import re
import urllib.request

import numpy as np
import pandas as pd

from . import _rbase as rb
from ._rbase import stop
from .scanFasta import scanFasta


def _headerField(x, i):
    out = []
    for h in x:
        p = h.split("|") if h is not None else []
        out.append(p[i - 1] if len(p) >= i else None)
    return np.array(out, dtype=object)


def _readFasta(fasta):
    with rb.suppressMessages():
        contigs = scanFasta(fasta)
    header = contigs["TranscriptID"].to_numpy()
    contigs["TranscriptID"] = _headerField(header, 1)
    contigs["GeneID"] = _headerField(header, 2)
    contigs["TranscriptType"] = _headerField(header, 8)
    return contigs


def _parseGTFtable(gtf):
    opener = gzip.open if gtf.endswith(".gz") else open
    with opener(gtf, "rt") as con:
        tx_lines = [l.rstrip("\n") for l in con if "\ttranscript\t" in l]
    def sub(pattern, x): return [m.group(1) if (m := re.match(pattern, s)) else s for s in x]
    return pd.DataFrame({"TranscriptID": sub(r'.*transcript_id "([^"]+)".*', tx_lines), "TranscriptType": sub(r'.*transcript_type "([^"]+)".*', tx_lines), "GeneID": sub(r'.*gene_id "([^"]+)".*', tx_lines), "canonical": ['tag "Ensembl_canonical"' in l for l in tx_lines], "MANE": ['tag "MANE_Select"' in l for l in tx_lines]})


_gencode_assembly = dict(mm39="Gencode_mouse", hg38="Gencode_human")


def _gencodeURL(assembly, release):
    return "https://ftp.ebi.ac.uk/pub/databases/gencode/%s/release_%s/gencode.v%s.annotation.gtf.gz" % (_gencode_assembly[assembly], release, release)


def _requireRelease(release):
    if release is None:
        raise stop("specify the GENCODE 'release' (e.g. release = \"M39\" for mm39, ", "release = \"47\" for hg38)")


def _gencodeGTF(assembly, release, cache):
    _requireRelease(release)
    url = _gencodeURL(assembly, release)
    os.makedirs(cache, exist_ok=True)
    gtf = os.path.join(cache, os.path.basename(url))
    if not os.path.exists(gtf):
        rb.message("Downloading ", url, " ...")
        _download(url, gtf)
    return gtf


def _download(url, dest):
    part = dest + ".part"
    try:
        try:
            urllib.request.urlretrieve(url, part)
        except Exception as err:
            raise stop("cannot download ", url, " (", str(err), "); check the internet connection or try again later")
        try:
            os.replace(part, dest)
        except OSError:
            raise stop("cannot save the download as '", dest, "'")
    finally:
        if os.path.exists(part): os.remove(part)
    return dest


def _gencodeTable(assembly, release, cache):
    base = re.sub(r"\.gtf\.gz$", "", os.path.basename(_gencodeURL(assembly, release)))
    rds = os.path.join(cache, base + ".txids.rds")
    tsv = os.path.join(cache, base + ".txids.tsv.gz")
    if os.path.exists(rds):
        from ._rds import readRDS
        tbl = readRDS(rds)
        if all(c in tbl.columns for c in ("GeneID", "canonical", "MANE")): return tbl
    if os.path.exists(tsv):
        tbl = pd.read_csv(tsv, sep="\t", dtype={"TranscriptID": str, "TranscriptType": str, "GeneID": str}, keep_default_na=False)
        return tbl
    tbl = _parseGTFtable(_gencodeGTF(assembly, release, cache))
    tbl.to_csv(tsv, sep="\t", index=False)
    return tbl
