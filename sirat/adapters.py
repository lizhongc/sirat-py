"""adapters.R: adapter read-through templates."""

import re

from ._rbase import stop

_adapterTemplates = {
    "nextera": dict(r1=["CTGTCTCTTATACACATCTCCGAGCCCACGAGAC", "ATCT"], r2=["CTGTCTCTTATACACATCTGACGCTGCCGACGA", "GTGTAGATCTCGGTGGTCGCCGTATCATTAAAAA"], r2_single="CTGTCTCTTATACACATCTGACGCTGCCGACGAGTGTAGATCTCGGTGGTCGCCGTATCATTAAAAA", i7="GAACTGAGCG", i5="CGCTCCACGA"),
    "truseq": dict(r1=["AGATCGGAAGAGCACACGTCTGAACTCCAGTCAC", "ATCTCGTATGCCGTCTTCTGCTTG"], r2=["AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGT", "GTGTAGATCTCGGTGGTCGCCGTATCATT"], r2_single="AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGTAGATCTCGGTGGTCGCCGTATCATT", i7="GTCCGCAC", i5=""),
}

_BAD = "adapter must be \"nextera\", \"truseq\" or a list of two read-through templates r1 and r2."


def _readThrough(adapter, index=None):
    i7 = None
    i5 = None
    if isinstance(index, str): index = index.upper()
    if isinstance(index, str) and re.search(r"^[ACGTN]+(\+[ACGTN]+)?\Z", index):
        parts = index.split("+")
        i7 = parts[0]
        i5 = parts[1] if len(parts) > 1 else ""
    if isinstance(adapter, str):
        if adapter not in _adapterTemplates: raise stop(_BAD)
        a = _adapterTemplates[adapter]
        if i7 is None:
            i7 = a["i7"]
            i5 = a["i5"]
        r1 = a["r1"][0] + i7 + a["r1"][1]
        r2 = a["r2"][0] + i5 + a["r2"][1] if i5 != "" else a["r2_single"]
    elif isinstance(adapter, dict) and "r1" in adapter and "r2" in adapter and isinstance(adapter["r1"], str) and isinstance(adapter["r2"], str):
        if i7 is None:
            i7 = ""
            i5 = ""
        def fill(tmpl): return tmpl.replace("{i7}", i7).replace("{i5}", i5)
        r1 = fill(adapter["r1"])
        r2 = fill(adapter["r2"])
    else: raise stop(_BAD)
    r = [r1.upper(), r2.upper()]
    if any(not re.search(r"^[ACGTN]*\Z", s) for s in r): raise stop("adapter templates may contain only A, C, G, T, N and the placeholders {i7} and {i5}.")
    return r
