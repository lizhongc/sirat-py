"""qualityProfile.R: base-quality profiles, estimated from FASTQ files or built in."""

import copy
import os

import numpy as np

from . import _rbase as rb
from ._rbase import stop
from ._rdata import RList, rclass, sysdata
from ._rstats import quantile, runif
from .adapters import _readThrough
from .utils import _checkFile, _openText

_PROBS = (0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75)


@rclass("qualityProfile")
class QualityProfile(RList):
    """a base-quality profile (R class "qualityProfile"); print() shows R's print.qualityProfile"""

    def __repr__(self):
        return _formatQualityProfile(self)


def _profiles():
    """.qualityProfiles, each of class qualityProfile"""
    q = sysdata().qualityProfiles
    for k, p in q.items():
        if not isinstance(p, QualityProfile): q[k] = QualityProfile(p)
    return q


def _qualityCounts(q1, q2, symbols=None, probs=_PROBS):
    if symbols is None: symbols = list(dict.fromkeys("".join(q1) + "".join(q2)))
    symbols = sorted(symbols, key=ord)
    code = np.array([ord(s) for s in symbols], dtype=np.int64)
    lut = np.zeros(256, dtype=np.int64)
    lut[code] = np.arange(1, code.size + 1)
    K = len(symbols)

    def states(q):
        L = np.array([len(s.encode()) for s in q], dtype=np.int64)
        b = lut[np.frombuffer("".join(q).encode(), dtype=np.uint8)]
        if np.any(b == 0): raise stop("quality strings contain symbols that are not in the profile.")
        first = np.cumsum(L) - L + 1
        cs = rb.cumsum((code[b - 1] - 33).astype(float))
        return dict(L=L, b=b, first=first, sum=cs[first + L - 2] - np.concatenate(([0.0], cs))[first - 1])
    a = states(q1)
    b = states(q2)
    nT = int(max(a["L"].max(), b["L"].max()))
    C = len(probs) + 1

    def classify(x):
        m = x["sum"] / x["L"]
        br = quantile(m, probs)
        return dict(br=br, cls=np.searchsorted(br, m, side="left") + 1)
    k1 = classify(a)
    k2 = classify(b)

    def count(x, cls):
        L = x["L"]
        pos = np.concatenate([np.arange(1, l + 1) for l in L])
        cl = np.repeat(cls, L)
        i = np.flatnonzero(pos < np.repeat(L, L))
        bb = x["b"]
        idx = (((cl[i] - 1) * (nT - 1) + (pos[i] - 1)) * K + (bb[i] - 1)) * K + bb[i + 1]
        tr = np.bincount(idx - 1, minlength=C * (nT - 1) * K * K).astype(np.int32).reshape((K, K, nT - 1, C), order="F")
        last = int(L.max()) - 1
        if last >= 1 and last < nT - 1: tr[:, :, last:nT - 1, :] = tr[:, :, [last - 1] * (nT - 1 - last), :]
        init = np.bincount((cls - 1) * K + bb[x["first"] - 1] - 1, minlength=C * K).astype(np.int32).reshape((C, K))
        return dict(init=init, trans=tr)
    c1 = count(a, k1["cls"])
    c2 = count(b, k2["cls"])
    classes = np.bincount((k1["cls"] - 1) * C + k2["cls"] - 1, minlength=C * C).astype(np.int32).reshape((C, C))
    return RList(symbols=np.array(symbols, dtype=object), quality=(code - 33).astype(np.int32), length=nT, classes=classes, classbreaks=RList(r1=k1["br"], r2=k2["br"]), init1=c1["init"], init2=c2["init"], trans1=c1["trans"], trans2=c2["trans"], nreads=len(q1))


def _profileFromCounts(cn, name="custom", source="", pseudo=0.5):
    K = len(cn.symbols)
    nT = cn.length

    def trans(tr):
        t = np.asarray(tr, dtype=float) + pseudo
        flat = t.reshape((K, -1), order="F")
        out = (flat / rb.colSums(flat)).reshape(t.shape, order="F")
        return np.asfortranarray(out.transpose(1, 0, 2, 3))

    def rows(x):
        x = np.asarray(x, dtype=float) + pseudo
        return np.asfortranarray(x / rb.rowSums(x).reshape(-1, 1))
    q = np.asarray(cn.quality, dtype=float)
    err = np.asfortranarray(np.tile(np.minimum(rb.rpow(10.0, -q / 10), 0.75), (nT, 1)))
    subst = np.full((4, 4), 1 / 3, order="F")
    np.fill_diagonal(subst, 0)
    cls = np.asarray(cn.classes, dtype=float)
    return QualityProfile(name=name, source=source, symbols=cn.symbols, quality=cn.quality, length=nT, classprob=np.asfortranarray(cls / rb.sum(cls)), classbreaks=cn.classbreaks, init1=rows(cn.init1), init2=rows(cn.init2), trans1=trans(cn.trans1), trans2=trans(cn.trans2), error1=err, error2=err.copy(), subst1=subst, subst2=subst.copy(), calibrated=False, nreads=cn.nreads)


def _readLines(con, n):
    out = []
    for _ in range(n):
        s = con.readline()
        if s == "": break
        out.append(s[:-1] if s.endswith("\n") else s)
    return out


def _sampleFastqQualities(fastq1, fastq2, n):
    r1, r2, s1 = [], [], []
    seen = 0
    chunk = 100000
    with _openText(fastq1) as c1, _openText(fastq2) as c2:
        while True:
            a = _readLines(c1, 4 * chunk)
            b = _readLines(c2, 4 * chunk)
            a = a[:max([0] + [i + 1 for i, s in enumerate(a) if s])]
            b = b[:max([0] + [i + 1 for i, s in enumerate(b) if s])]
            if len(a) % 4 or len(b) % 4: raise stop("fastq1 and fastq2 must have four lines per read.")
            if len(a) != len(b): raise stop("fastq1 and fastq2 have different numbers of reads.")
            if not a: break
            qa, qb, sa = a[3::4], b[3::4], a[1::4]
            m = len(qa)
            idx = seen + np.arange(1, m + 1)
            fill = idx <= n
            nf = int(fill.sum())
            if nf:
                r1 += qa[:nf]
                r2 += qb[:nf]
                s1 += sa[:nf]
            rest = np.flatnonzero(~fill)
            if rest.size:
                j = np.floor(runif(rest.size) * idx[rest]) + 1
                keep = j <= n
                for jj, rr in zip(j[keep].astype(np.int64), rest[keep]):
                    r1[jj - 1] = qa[rr]
                    r2[jj - 1] = qb[rr]
                    s1[jj - 1] = sa[rr]
            seen += m
    return dict(q1=r1, q2=r2, s1=s1, total=seen)


def estimateQualityProfile(fastq1, fastq2, n=1e6, name="custom", adapter=None):
    """Quality Profiles: Built-in or Estimated from Paired FASTQ Files.

    estimateQualityProfile estimates a quality profile, as used by simBulk, from the quality strings
    of real paired-end reads. getQualityProfile returns a built-in profile as an object.

    Parameters
    ----------
    fastq1
        character strings giving the R1 and R2 FASTQ files (gzipped or not), with the read pairs in
        the same order.
    fastq2
        character strings giving the R1 and R2 FASTQ files (gzipped or not), with the read pairs in
        the same order.
    n
        number of read pairs used, a whole number of at least 100, drawn uniformly from the whole
        files by reservoir sampling with R's random number generator (see set.seed).
    name
        name of the profile; for getQualityProfile, one of the bulk profiles "novaseqx-150",
        "novaseqx-150-nextera", "novaseqx-100", "novaseq6000-100", "nextseq2000-66" and
        "nextseq500-81", or the droplet profiles "novaseq-10x", "novaseq-10x-v2",
        "novaseq-10x-nuclei" and "nextseq-dropseq" (see simCells).
    adapter
        the adapter of the library: "nextera", "truseq" or a list of two read-through templates (see
        simBulk). If None, it is detected from the sampled R1 reads: the adapter whose first 12
        bases occur in more reads; "nextera", with a message, if neither occurs, as in adapter-
        trimmed reads.

    Returns
    -------
    An object of class qualityProfile, a list with the symbols and quality values of the states, the
    read length, the class probabilities, the initial distributions and transition matrices of R1
    and R2 for each class, the error rates per cycle and state, the substitution matrices and the
    adapter.

    Details
    -------
    Each read is put in a class by quantiles of its mean quality (1, 2.5, 5, 10, 20, 35, 50 and 75
    percent), separately for R1 and R2, so that each class holds reads of similar quality; the joint
    table of the R1 and R2 classes keeps the dependence between mates. Within each class, the
    quality values along R1 and along R2 are counted as first-order Markov chains: the distribution
    at the first cycle and the transitions from each cycle to the next, with a pseudo-count of 0.5.
    The quality values become the states of the chains, in increasing order of quality; binned
    qualities, as on recent Illumina instruments, give few states. The profile has nominal error
    rates 10^{-Q/10} and uniform substitutions; the built-in profiles of simBulk were calibrated
    against the genome instead. The read length of the profile is the longest read in the sample;
    simBulk writes reads of this length. A profile fixes the read length and the adapter of the
    simulated reads; its adapter element can be changed, for example to simulate a TruSeq library
    with the NovaSeq X profile. A profile changed by hand is checked when it is used: its class
    probabilities, initial distributions, transitions and substitutions must be non-negative and sum
    to 1, its error rates must be from 0 to 1, and its quality values whole numbers from 0 to 93.
    Empty lines at the end of a FASTQ file are ignored.

    See Also
    --------
    simBulk

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    fastq1 = _checkFile(fastq1, "fastq1")
    fastq2 = _checkFile(fastq2, "fastq2")
    if not rb.isNumeric(n) or rb.length(n) != 1 or not np.isfinite(rb.num(n)) or rb.num(n) < 100 or rb.num(n) != round(rb.num(n)): raise stop("n must be a whole number of at least 100.")
    if rb.num(n) > 2147483647: raise stop("n must be at most ", 2147483647, ".")
    if adapter is not None: _readThrough(adapter)
    q = _sampleFastqQualities(fastq1, fastq2, int(rb.num(n)))
    if q["total"] < 100: raise stop("too few reads to estimate a profile.")
    if any(len(s) < 2 for s in q["q1"]) or any(len(s) < 2 for s in q["q2"]): raise stop("reads must be at least 2 bases long.")
    p = _profileFromCounts(_qualityCounts(q["q1"], q["q2"]), name=name, source=os.path.basename(fastq1) + " " + os.path.basename(fastq2))
    p.adapter = _detectAdapter(q["s1"]) if adapter is None else adapter
    return p


def _detectAdapter(s):
    nx = sum("CTGTCTCTTATA" in x for x in s)
    ts = sum("AGATCGGAAGAG" in x for x in s)
    if nx + ts == 0:
        rb.message("No adapter found in the reads; using \"nextera\". Set the adapter with the argument adapter.")
        return "nextera"
    return "nextera" if nx >= ts else "truseq"


def _sQuote(x):
    return "‘" + x + "’"


def getQualityProfile(name="novaseqx-150"):
    """Quality Profiles: Built-in or Estimated from Paired FASTQ Files.

    estimateQualityProfile estimates a quality profile, as used by simBulk, from the quality strings
    of real paired-end reads. getQualityProfile returns a built-in profile as an object.

    Parameters
    ----------
    fastq1
        character strings giving the R1 and R2 FASTQ files (gzipped or not), with the read pairs in
        the same order.
    fastq2
        character strings giving the R1 and R2 FASTQ files (gzipped or not), with the read pairs in
        the same order.
    n
        number of read pairs used, a whole number of at least 100, drawn uniformly from the whole
        files by reservoir sampling with R's random number generator (see set.seed).
    name
        name of the profile; for getQualityProfile, one of the bulk profiles "novaseqx-150",
        "novaseqx-150-nextera", "novaseqx-100", "novaseq6000-100", "nextseq2000-66" and
        "nextseq500-81", or the droplet profiles "novaseq-10x", "novaseq-10x-v2",
        "novaseq-10x-nuclei" and "nextseq-dropseq" (see simCells).
    adapter
        the adapter of the library: "nextera", "truseq" or a list of two read-through templates (see
        simBulk). If None, it is detected from the sampled R1 reads: the adapter whose first 12
        bases occur in more reads; "nextera", with a message, if neither occurs, as in adapter-
        trimmed reads.

    Returns
    -------
    An object of class qualityProfile, a list with the symbols and quality values of the states, the
    read length, the class probabilities, the initial distributions and transition matrices of R1
    and R2 for each class, the error rates per cycle and state, the substitution matrices and the
    adapter.

    Details
    -------
    Each read is put in a class by quantiles of its mean quality (1, 2.5, 5, 10, 20, 35, 50 and 75
    percent), separately for R1 and R2, so that each class holds reads of similar quality; the joint
    table of the R1 and R2 classes keeps the dependence between mates. Within each class, the
    quality values along R1 and along R2 are counted as first-order Markov chains: the distribution
    at the first cycle and the transitions from each cycle to the next, with a pseudo-count of 0.5.
    The quality values become the states of the chains, in increasing order of quality; binned
    qualities, as on recent Illumina instruments, give few states. The profile has nominal error
    rates 10^{-Q/10} and uniform substitutions; the built-in profiles of simBulk were calibrated
    against the genome instead. The read length of the profile is the longest read in the sample;
    simBulk writes reads of this length. A profile fixes the read length and the adapter of the
    simulated reads; its adapter element can be changed, for example to simulate a TruSeq library
    with the NovaSeq X profile. A profile changed by hand is checked when it is used: its class
    probabilities, initial distributions, transitions and substitutions must be non-negative and sum
    to 1, its error rates must be from 0 to 1, and its quality values whole numbers from 0 to 93.
    Empty lines at the end of a FASTQ file are ignored.

    See Also
    --------
    simBulk

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    q = _profiles()
    if not isinstance(name, str) or name not in q: raise stop("name must be one of ", ", ".join(_sQuote(k) for k in q), ".")
    return _getQualityProfile(name)


def _formatQualityProfile(x):
    def cat(*a): return " ".join(str(v) for v in a)
    g = x.get
    two = g("length1") is not None and g("length2") is not None and (g("length1") != x.length or g("length2") != x.length)
    sym = np.atleast_1d(x.symbols)
    out = [cat("Quality profile", _sQuote(x.name), "")]
    out.append(cat("  read length", f"{g('length1')} (R1) and {g('length2')} (R2)" if two else rb.asCharacter(x.length), "; quality values", " ".join(f"{s}=Q{rb.asCharacter(q)}" for s, q in zip(sym, np.atleast_1d(x.quality))), ";", np.shape(x.init1)[0], "quality classes per mate"))
    out.append(cat("  adapter", x.adapter if isinstance(x.adapter, str) else "custom read-through templates", "; droplet protocol " + g("protocol") if g("protocol") is not None else "", "; TSO reads " + rb.asCharacter(g("tso_rate")) if g("tso_rate") is not None and g("tso_rate") > 0 else "", ""))
    out.append(cat("  estimated from", f"{int(x.nreads):,}", "read pairs;", "calibrated error rates" if rb.isTRUE(g("calibrated")) else "nominal error rates 10^(-Q/10)", ""))
    return "\n".join(out)


def _getQualityProfile(x):
    if isinstance(x, str):
        q = _profiles()
        if x not in q: raise stop("quality.profile must be one of ", ", ".join(_sQuote(k) for k in q), ", or a profile from estimateQualityProfile().")
        x = copy.deepcopy(q[x])
    if not isinstance(x, QualityProfile): raise stop("quality.profile must be the name of a built-in profile or a profile from estimateQualityProfile().")
    sym = np.atleast_1d(x.symbols)
    K = sym.size
    nT = x.length
    C = np.shape(x.init1)[0]
    sh = lambda a: tuple(np.shape(a))
    ok = 1 <= K <= 64 and 1 <= C <= 16 and sh(x.classprob) == (C, C) and all(len(s) == 1 for s in sym) and np.size(x.quality) == K and sh(x.init1) == (C, K) and sh(x.init2) == (C, K) and sh(x.trans1) == (K, K, nT - 1, C) and sh(x.trans2) == (K, K, nT - 1, C) and sh(x.error1) == (nT, K) and sh(x.error2) == (nT, K) and sh(x.subst1) == (4, 4) and sh(x.subst2) == (4, 4)
    if not ok: raise stop("quality.profile is not a valid quality profile.")

    def prob(a, margin):
        a = np.asarray(a)
        if not rb.isNumeric(a) or not np.all(np.isfinite(a)) or not np.all(a >= 0): return False
        s = a.sum() if margin is None else a.sum(axis=margin)
        return bool(np.all(np.abs(s - 1) < 1e-6))
    bad = {"classprob": not prob(x.classprob, None), "init1": not prob(x.init1, 1), "init2": not prob(x.init2, 1), "trans1": not prob(x.trans1, 1), "trans2": not prob(x.trans2, 1), "subst1": not prob(x.subst1, 1), "subst2": not prob(x.subst2, 1)}
    if any(bad.values()): raise stop("quality.profile has probabilities that are missing, negative or do not sum to 1: ", ", ".join(k for k, v in bad.items() if v), ".")

    def rate(a):
        a = np.asarray(a)
        return rb.isNumeric(a) and bool(np.all(np.isfinite(a))) and bool(np.all((a >= 0) & (a <= 1)))
    if not rate(x.error1) or not rate(x.error2): raise stop("quality.profile has error rates that are missing or outside 0 to 1.")
    qv = np.atleast_1d(x.quality)
    if not rb.isNumeric(qv) or not np.all(np.isfinite(qv)) or np.any(qv != np.round(qv)) or np.any((qv < 0) | (qv > 93)): raise stop("quality.profile has quality values that are not whole numbers from 0 to 93.")
    if x.get("adapter") is None: raise stop("quality.profile has no adapter; set it, for example p$adapter <- \"nextera\".")
    _readThrough(x.adapter)
    return x


def _profileForC(p):
    f = lambda a: np.asfortranarray(np.asarray(a, dtype=float))
    return {"symbols": "".join(np.atleast_1d(p.symbols)), "quality": np.atleast_1d(np.asarray(p.quality)).astype(np.int32), "classprob": f(p.classprob), "init1": f(p.init1), "init2": f(p.init2), "trans1": f(p.trans1), "trans2": f(p.trans2), "error1": f(p.error1), "error2": f(p.error2), "subst1": f(p.subst1), "subst2": f(p.subst2), "length": int(p.length)}
