"""background.R: reads from outside the transcripts (intronic, intergenic, rRNA)."""

import re

import numpy as np

from . import _core
from . import _rbase as rb
from ._rbase import stop
from .utils import _checkFile


def _readBackground(background, transcript_file, expression_levels):
    background = _checkFile(background, "background")
    h = _core.C_fastaHeaders(background)
    header = list(h["header"]) if not isinstance(h["header"], str) else [h["header"]]
    hlen = np.atleast_1d(h["length"])
    if not re.search(r"^#shares ", header[0]): raise stop("background: the first line must be the shares line '>#shares intronic=<f> intergenic=<f> rRNA=<f>'.")
    kv = [x.split("=") for x in re.split(r" +", re.sub(r"^#shares +", "", header[0], count=1))]

    def asnum(x):
        try: return float(x)
        except (TypeError, ValueError): return np.nan
    sh = [asnum(x[1]) if len(x) > 1 else np.nan for x in kv]
    nm = [x[0] for x in kv]
    src = ["intronic", "intergenic", "rRNA"]
    if set(nm) != set(src) or np.any(np.isnan(sh)) or np.any(np.array(sh) < 0): raise stop("background: the shares line must give intronic, intergenic and rRNA, each a number >= 0.")
    sh = np.array([sh[nm.index(s)] for s in src])
    if rb.sum(sh) >= 1: raise stop("background: the shares must add up to less than 1.")
    k = np.array([not re.search(r"^#shares ", x) for x in header])
    hd = [x for x, kk in zip(header, k) if kk]
    if not hd: raise stop("background: the file has no records.")
    id_ = [re.sub(r"[ \t].*", "", x, flags=re.S) for x in hd]
    source = [re.sub(r"\..*", "", x, flags=re.S) for x in id_]
    if any(s not in src for s in source): raise stop("background: record names must start with their source, intronic, intergenic or rRNA, and a dot (first: ", [i for i, s in zip(id_, source) if s not in src][0], ").")
    group = rb.match(source, src).astype(np.int32)
    weight = np.ones(len(id_))
    ii = np.flatnonzero(group == 1)
    if ii.size:
        th = _core.C_fastaHeaders(transcript_file)["header"]
        th = [th] if isinstance(th, str) else list(th)
        key = [re.sub(r"\.[0-9]+$", "", re.sub(r"[ \t|].*", "", x, flags=re.S)) for x in th if not re.search(r"^#shares ", x)]
        ev = np.asarray(expression_levels, dtype=float)
        listed = [rb.match([re.sub(r"\.[0-9]+$", "", y) for y in re.sub(r".* ", "", hd[i], flags=re.S).split(",")], key) for i in ii]
        if sh[0] > 0 and all(np.all(m == 0) for m in listed): raise stop("background: no transcript listed in the intronic records is in transcript.file (a different annotation?).")
        weight[ii] = [rb.sum(ev[m[m > 0] - 1]) for m in listed]
    return dict(file=background, weight=weight.astype(float), group=group, share=np.concatenate(([0.0], sh)), id=id_, source=source, length=hlen[k])
