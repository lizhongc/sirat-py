"""Port of the R package's tests/transcripts.R: one test per section("..."). Random numbers are R's: each test reseeds where the R
script reseeds; objects the R script carries from one section to the next (and the random number
state they leave) are module-scoped fixtures that replay R's draws in R's order."""

import contextlib
import copy
import hashlib
import gzip
import importlib
import io
import itertools
import os
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import sirat
from sirat import (backgroundSequences, caseNames, makeBaseline, makeDesign, registerCase, simFASTQ,
                   simParams, simTPM)
from sirat import _rbase as rb
from sirat._rstats import rexp, rnorm, rpois, runif, sample, set_seed, trigamma

from rhelpers import allEqual

design = importlib.import_module("sirat.design")
gencode = importlib.import_module("sirat.gencode")
engine = importlib.import_module("sirat.engine")
simulate = importlib.import_module("sirat.simulate")
simAbundance = importlib.import_module("sirat.simAbundance")
baselineGene = importlib.import_module("sirat.baselineGene")
baselineTx = importlib.import_module("sirat.baselineTx")
abm = importlib.import_module("sirat.abundanceModels")

_getCase = design._getCase
_readFasta = gencode._readFasta

FIT_TESTS = os.environ.get("SIRAT_TEST_FITS") == "true"
ERRORS = (ValueError, RuntimeError, OSError, TypeError, KeyError)



def rand_seq(n):
    return "".join(sample(np.array(["A", "C", "G", "T"], dtype=object), n, True))


def make_synth_fasta(path, n_multi=15, n_single=10, tx_per_multi=3, len_=600):
    headers, seqs = [], []
    tid = itertools.count(1)

    def emit(g, t):
        h = "|".join([f"ENSMUST{next(tid):011d}.1", f"ENSMUSG{g:011d}.1", "-", "-", f"Gene{g}-{t:03d}", f"Gene{g}", str(len_), "protein_coding"])
        headers.append(h)
        seqs.append(rand_seq(len_))
    for g in range(1, n_multi + 1):
        for t in range(1, tx_per_multi + 1): emit(g, t)
    for g in range(1, n_single + 1): emit(n_multi + g, 1)
    with open(path, "w") as f:
        f.write("".join(f">{h}\n{s}\n" for h, s in zip(headers, seqs)))
    return [re.sub(r"\|.*$", "", h) for h in headers]


def odds(u):
    return u / (1 - u)


_tmpcount = itertools.count(1)


def tempfile(d, prefix="file", fileext=""):
    """R's tempfile(): a new path (not created) under the directory d"""
    return os.path.join(str(d), f"{prefix}{next(_tmpcount)}{fileext}")


def errmsg(fun):
    """tryCatch(fun(), error = function(e) conditionMessage(e))"""
    try:
        fun()
    except ERRORS as e:
        return str(e)
    return None


def is_error(fun):
    """inherits(tryCatch(fun(), error = function(e) e), "error")"""
    return errmsg(fun) is not None


def grepl(pattern, x):
    return x is not None and re.search(pattern, x) is not None


def warns(fun):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        val = fun()
    return dict(value=val, warnings=[str(x.message) for x in w])


def msgs(fun):
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        v = fun()
    return dict(value=v, msg=buf.getvalue().splitlines())


def read_delim(f, **kw):
    """read.delim(f): tab-separated, "NA" is missing"""
    return pd.read_csv(f, sep="\t", keep_default_na=False, na_values=["NA"], **kw)


def read_lines(f):
    op = gzip.open if str(f).endswith(".gz") else open
    with op(f, "rt") as con:
        return con.read().splitlines()


def write_quant(path, name, reads, efflen):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    reads = np.asarray(reads, dtype=float)
    efflen = np.asarray(efflen, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        tpm = reads / efflen
        TPM = 1e6 * tpm / tpm.sum()
    cols = [name, efflen + 100, efflen, TPM, reads]
    with open(path, "w") as f:
        f.write("Name\tLength\tEffectiveLength\tTPM\tNumReads\n")
        for r in range(len(name)):
            f.write("\t".join(rb.asCharacter(c[r]) for c in cols) + "\n")


def gtf_row(feature, attrs):
    return "\t".join(["chr1", "HAVANA", feature, "1", "100", ".", "+", ".", attrs])


def seed_cache(d, lines, assembly="mm39", release="TEST"):
    cache = tempfile(d, "sirat-cache-")
    os.makedirs(cache)
    gz = os.path.join(cache, os.path.basename(gencode._gencodeURL(assembly, release)))
    with gzip.open(gz, "wt") as con:
        con.write("\n".join(lines) + "\n")
    return cache


DE1 = dict(DTE=dict(prop=0.2, lfc=1), DTU=dict(prop=0.3, lfc=2), DTEDTU=dict(prop=0.2, lfc=1))
GRP3 = ["A", "A", "B", "B", "C", "C"]
G4 = ["A", "A", "B", "B"]
NM1 = ["T1|G1|-|-|-|-|1|protein_coding|", "T2|G1|-|-|-|-|1|retained_intron|", "T3|G2|-|-|-|-|1|protein_coding|", "T4|G3|-|-|-|-|1|protein_coding|"]
EL1 = [100, 200, 300, 100]
TAG_LINES = [gtf_row("transcript", 'gene_id "G1"; transcript_id "T1"; transcript_type "protein_coding"; tag "basic"; tag "Ensembl_canonical"; tag "MANE_Select";'), gtf_row("transcript", 'gene_id "G1"; transcript_id "T2"; transcript_type "retained_intron";'), gtf_row("transcript", 'gene_id "G2"; transcript_id "T3"; transcript_type "protein_coding"; tag "Ensembl_canonical";'), gtf_row("transcript", 'gene_id "G3"; transcript_id "T4"; transcript_type "protein_coding"; tag "Ensembl_canonical";')]


@pytest.fixture(scope="module")
def tmpd(tmp_path_factory):
    return tmp_path_factory.mktemp("transcripts")


@pytest.fixture(scope="module")
def base(tmpd):
    """R 48-55: the synthetic FASTA, its contigs and the baseline blc, drawn after section 1"""
    set_seed(1)
    for i in range(50):
        runif(4, 1, 10); rnorm(1, 0, 2); sample(4, 1)
    fa = tempfile(tmpd, fileext=".fa")
    make_synth_fasta(fa, n_multi=15, n_single=10)
    contigs = _readFasta(fa)

    def make_bl(b):
        return pd.DataFrame({"TranscriptID": contigs["TranscriptID"], "GeneID": contigs["GeneID"], "Baseline": b / b.sum(), "EffectiveLength": 500.0})
    blc = make_bl(runif(len(contigs), 1, 100))

    def st(group, baseline=None, **kw):
        return simTPM(blc if baseline is None else baseline, group=group, params=simParams(var=trigamma(20)), **kw)
    return dict(fa=fa, contigs=contigs, make_bl=make_bl, blc=blc, st=st)



def test_DE_cases_DTE_DTU_DTEDTU_effects():
    assert set(caseNames()) == {"DTE", "DTU", "DTUswap", "DTEDTU"}
    set_seed(1)
    for i in range(50):
        B = runif(4, 1, 10); l = float(rnorm(1, 0, 2)[0]); a = int(sample(4, 1)[0])
        dte = _getCase("DTE")["effect"](B, l, None)
        assert allEqual(dte, B * 2 ** l) and allEqual(dte / dte.sum(), B / B.sum())
        dtu = _getCase("DTU")["effect"](B, l, a)
        u = B / B.sum(); v = dtu / dtu.sum()
        vr, ur = np.delete(v, a - 1), np.delete(u, a - 1)
        assert allEqual(dtu.sum(), B.sum())
        assert allEqual(np.log2(odds(v[a - 1]) / odds(u[a - 1])), l)
        assert allEqual(vr / ur, np.repeat(vr[0] / ur[0], 3))
        dd = _getCase("DTEDTU")["effect"](B, l, a)
        assert allEqual(dd[a - 1], B[a - 1] * 2 ** l) and np.array_equal(np.delete(dd, a - 1), np.delete(B, a - 1))
    assert not _getCase("DTU")["eligible"](np.array([1., 0, 0])) and _getCase("DTU")["eligible"](np.array([1., 0, 2]))
    assert not _getCase("DTE")["eligible"](np.array([0., 0])) and _getCase("DTE")["eligible"](np.array([5.]))
    err_cat = errmsg(lambda: _getCase("NOPE"))
    assert grepl("unknown DE case", err_cat)
    sw = _getCase("DTUswap")
    B = np.array([2., 9, 1, 5])
    iso = sw["isoform"](B)
    assert np.array_equal(iso, [2, 4]) and iso.dtype.kind == "i"
    assert np.array_equal(sw["effect"](B, 0, np.array([2, 4])), [2, 5, 1, 9])
    assert allEqual(sw["size"](B, np.array([2, 4])), np.log2(5 / 9))
    assert not sw["eligible"](np.array([3., 3, 1])) and not sw["eligible"](np.array([4., 0, 0])) and sw["eligible"](np.array([3., 2, 0]))
    assert _getCase("DTE")["centre"] is True and _getCase("DTEDTU")["centre"] is True
    assert _getCase("DTU")["centre"] is False and _getCase("DTUswap")["centre"] is False


def test_makeDesign_per_case_and_per_level(base):
    blc, contigs = base["blc"], base["contigs"]
    set_seed(2)
    d = makeDesign(blc, GRP3, DE1)
    assert list(d.columns) == ["GeneID", "level", "case", "lfc", "isoform"]
    assert set(d["level"]) == {"B", "C"} and not d[["GeneID", "level"]].duplicated().any()
    for lev in ("B", "C"):
        n = lambda cs: int(((d["case"] == cs) & (d["level"] == lev)).sum())
        assert n("DTE") == round(0.2 * 25) and n("DTU") == round(0.3 * 15) and n("DTEDTU") == round(0.2 * 15)
    assert (d["lfc"][d["case"] == "DTE"].abs() == 1).all() and (d["lfc"][d["case"] == "DTU"].abs() == 2).all()
    assert rb.isNA(d["isoform"][d["case"] == "DTE"]).all()
    nd = d[d["case"] != "DTE"]
    assert np.array_equal(contigs["GeneID"].to_numpy()[rb.match(nd["isoform"], contigs["TranscriptID"]) - 1], nd["GeneID"].to_numpy())
    assert sorted(d["GeneID"][d["level"] == "B"]) != sorted(d["GeneID"][d["level"] == "C"])
    set_seed(3)
    du = makeDesign(blc, ["A", "B"], dict(DTE=dict(prop=1, lfc=0.5, dist="uniform")))
    dn = makeDesign(blc, ["A", "B"], dict(DTE=dict(prop=1, lfc=4, dist="normal")))
    assert len(du) == 25 and (du["lfc"].abs() <= 0.5).all() and du["lfc"].nunique() == 25
    assert len(dn) == 25 and np.std(dn["lfc"], ddof=1) > 1
    assert abs(np.std(simAbundance._drawLFC(100000, 2, "normal"), ddof=1) / 2 - 1) < 0.02
    dd0 = makeDesign(blc, ["A", "B"], dict(DTE=dict(prop=0.2)))
    assert len(dd0) == 5 and (dd0["lfc"].abs() == 1).all() and len(makeDesign(blc, ["A", "B"], {})) == 0
    err_many = errmsg(lambda: makeDesign(blc, ["A", "B"], dict(DTU=dict(prop=0.8), DTEDTU=dict(prop=0.5))))
    assert grepl("level 'B': 8 'DTEDTU' genes are needed but only 3", err_many)
    for bad in [dict(DTE=dict(prop=2)), dict(DTE=dict(prop=0.1, lfc=-1)), dict(DTE=dict(prop=0.1, dist="x")), dict(NOPE=dict(prop=0.1)), dict(DTE=dict(prop=0.1, dist=["null", "uniform", "normal"])), [dict(prop=0.1)]]:
        assert is_error(lambda: makeDesign(blc, ["A", "B"], bad))


def test_simTPM_design_lfc_status_and_TPM_invariants(base):
    blc, contigs, st = base["blc"], base["contigs"], base["st"]
    set_seed(11)
    res = st(["A"] * 3 + ["B"] * 3, de=DE1)
    n = len(contigs)
    assert isinstance(res, simulate.SimTPM) and res.tpm.shape == (n, 6)
    assert list(res.tpm.index) == list(contigs["TranscriptID"])
    assert list(res.tpm.columns) == [f"{g}_rep{k}" for g in "AB" for k in (1, 2, 3)]
    assert allEqual(res.tpm.sum(axis=0), np.repeat(1e6, 6)) and allEqual(res.mean.sum(axis=0), np.repeat(1e6, 2))
    assert not res.tpm.isna().any().any() and list(res.lfc.columns) == ["A", "B"] and list(res.lfcVsFirst.columns) == ["B"]
    assert res.deVsFirst.equals(res.lfcVsFirst != 0) and list(res.size.index) == ["A", "B"]
    L = res.lfc.to_numpy()
    M = blc["Baseline"].to_numpy().reshape(-1, 1) * 2 ** L
    size = res.size.to_numpy()
    assert allEqual(size, M.sum(axis=0))
    assert allEqual(res.mean, 1e6 * M / size)
    assert allEqual(res.lfcVsFirst["B"], res.lfc["B"] - res.lfc["A"])
    assert allEqual(res.mean["B"] / res.mean["A"], 2 ** res.lfcVsFirst["B"] * size[0] / size[1])
    gene = contigs["GeneID"].to_numpy()
    for r in range(len(res.design)):
        i = gene == res.design["GeneID"][r]
        l = res.design["lfc"][r]
        assert (res.gene_status["B"][i] == res.design["case"][r]).all()
        if res.design["case"][r] == "DTE":
            assert allEqual(res.lfcVsFirst["B"][i], np.repeat(l, i.sum()))
            assert allEqual(L[i, :], np.tile([-l / 2, l / 2], (i.sum(), 1)))
        if res.design["case"][r] == "DTU": assert (res.lfc["A"][i] == 0).all()
    first = ~pd.Series(gene).duplicated().to_numpy()
    assert int((res.gene_status["B"].to_numpy()[first] == "Null").sum()) == 25 - len(res.design)
    out = repr(res).split("\n")
    assert grepl("B vs A: DTE = 5, DTEDTU = 3, DTU = 4, Null = 13 genes", out[2])


def test_simTPM_a_given_design_table(base):
    blc, contigs, st = base["blc"], base["contigs"], base["st"]
    tx, gid = contigs["TranscriptID"].to_numpy(), contigs["GeneID"].to_numpy()
    dt = pd.DataFrame({"GeneID": gid[[0, 3, 6]], "level": "B", "case": ["DTE", "DTU", "DTEDTU"], "lfc": [1.5, -2, 3], "isoform": np.array([None, tx[4], tx[8]], dtype=object)})
    set_seed(12)
    rd = st(["A", "B"], de=dt)
    V = rd.lfcVsFirst["B"].to_numpy()
    B = blc["Baseline"].to_numpy()
    assert rd.design.equals(dt)
    assert allEqual(V[[0, 1, 2, 8]], [1.5, 1.5, 1.5, 3]) and (V[6:8] == 0).all()
    assert allEqual(np.sum(B[3:6] * 2 ** V[3:6]), np.sum(B[3:6])) and (V[9:] == 0).all()
    bad_d = [dt.assign(level="A"), pd.concat([dt, dt.iloc[[0]]], ignore_index=True), dt.assign(case="NOPE"), dt.assign(isoform=np.array([None, None, tx[8]], dtype=object)), dt.assign(GeneID=[gid[0], gid[3], gid[45]]), dt[["GeneID", "level", "lfc"]]]
    for x in bad_d: assert is_error(lambda: st(["A", "B"], de=x))
    set_seed(13)
    ds = makeDesign(blc, ["A", "B"], dict(DTUswap=dict(prop=0.4, lfc=9, dist="uniform")))
    assert len(ds) == 6 and (ds["case"] == "DTUswap").all()
    for r in range(len(ds)):
        i = np.flatnonzero(gid == ds["GeneID"][r]); Bi = B[i]
        top = tx[i][np.argsort(-Bi, kind="stable")[:2]]
        assert ds["isoform"][r] == ";".join(top) and allEqual(ds["lfc"][r], np.log2(np.sort(Bi)[::-1][1] / Bi.max()))
    rs = st(["A", "B"], de=ds)
    for r in range(len(ds)):
        i = np.flatnonzero(gid == ds["GeneID"][r])
        assert allEqual(np.sort(rs.lfcVsFirst["B"].to_numpy()[i])[[0, 2]], [ds["lfc"][r], -ds["lfc"][r]])
        assert rs.deVsFirst["B"].to_numpy()[i].sum() == 2
    dsg = pd.DataFrame({"GeneID": [gid[0]], "level": "B", "case": "DTUswap", "lfc": np.nan, "isoform": ";".join(tx[0:2])})
    rg = st(["A", "B"], de=dsg)
    lg = rg.design["lfc"][0]
    assert allEqual(lg, np.log2(B[1] / B[0])) and allEqual(rg.lfcVsFirst["B"].to_numpy()[0:2], [lg, -lg])
    err_sw = errmsg(lambda: st(["A", "B"], de=dsg.assign(isoform=tx[0])))
    assert grepl("needs two isoforms", err_sw)


def test_design_tables_factor_lfc_one_target_for_DTU_DTEDTU_distinct_targets_no_op_rows():
    b2 = pd.DataFrame({"TranscriptID": ["t1", "t2"], "GeneID": "g", "Baseline": [2.0, 1.0]})
    row = lambda **k: pd.DataFrame({"GeneID": "g", "level": "B", **k})
    rf = simTPM(b2, ["A", "B"], de=row(case=["DTE"], lfc=pd.Categorical(["-2"]), isoform=[None]))
    assert allEqual(rf.lfcVsFirst["B"].to_numpy(), [-2, -2])
    msg = lambda d, g=("A", "B"): errmsg(lambda: simTPM(b2, list(g), de=d))
    assert grepl("'DTU' needs one isoform", msg(row(case=["DTU"], lfc=1.0, isoform="t1;t2")))
    assert grepl("'DTEDTU' needs one isoform", msg(row(case=["DTEDTU"], lfc=1.0, isoform="t1;t2")))
    assert grepl("distinct expressed isoforms", msg(row(case=["DTUswap"], lfc=np.nan, isoform="t1;t1")))
    assert grepl("changes nothing", msg(row(case=["DTE"], lfc=0.0, isoform=[None])))
    d = pd.DataFrame({"GeneID": "g", "level": ["B", "C"], "case": ["DTEDTU", "DTUswap"], "lfc": [2.0, np.nan], "isoform": ["t1", "t1;t2"]})
    assert grepl("changes nothing against the reference level after the centring", msg(d, ("A", "B", "C")))
    b3 = pd.DataFrame({"TranscriptID": ["t1", "t2", "u1"], "GeneID": ["g", "g", "h"], "Baseline": [2.0, 1.0, 1.0]})
    dc = pd.DataFrame({"GeneID": ["g", "h"], "level": "B", "case": ["DTU", "DTE"], "lfc": [1.0, -1.0], "isoform": ["t1", None]})
    df = dc.copy()
    for v in ["GeneID", "level", "case", "isoform"]: df[v] = pd.Categorical(df[v])
    set_seed(5); rc5 = simTPM(b3, ["A", "B"], de=dc)
    set_seed(5); rf5 = simTPM(b3, ["A", "B"], de=df)
    assert rc5.design.equals(rf5.design) and rc5.tpm.equals(rf5.tpm)
    bt = pd.DataFrame({"TranscriptID": [f"t{i}" for i in range(1, 401)], "GeneID": [f"g{i}" for i in range(1, 201) for _ in range(2)], "Baseline": [2.0, 1.0] * 200})
    for s in range(1, 6):
        set_seed(s)
        rt = simTPM(bt, ["A", "B", "C"], de=dict(DTEDTU=dict(prop=0.3, lfc=2), DTUswap=dict(prop=0.3)))
        sw = rt.design[rt.design["case"] == "DTUswap"]
        assert len(sw) == 2 * 60
        first = [x.split(";")[0] for x in sw["isoform"]]
        assert all(bool(rt.deVsFirst.loc[t, lev]) for t, lev in zip(first, sw["level"]))
    registerCase("Noop", eligible=lambda B: np.sum(B > 0) >= 2, effect=lambda B, lfc, a: B)
    try:
        set_seed(1)
        assert grepl("level 'B': no eligible gene is left for 'Noop'", errmsg(lambda: makeDesign(bt.iloc[:8], ["A", "B"], de=dict(Noop=dict(prop=0.5)))))
    finally:
        del design._cases["Noop"]


def test_simTPM_centred_DTE_DTEDTU_over_3_groups_usage_cases_on_the_reference(base):
    blc, contigs, st = base["blc"], base["contigs"], base["st"]
    tx = contigs["TranscriptID"].to_numpy()
    gid = contigs["GeneID"].to_numpy()
    d3 = pd.DataFrame({"GeneID": gid[[0, 3, 3, 6, 6, 9, 9, 12, 12, 15, 15]], "level": ["B", "B", "C", "B", "C", "B", "C", "B", "C", "B", "C"], "case": ["DTE", "DTEDTU", "DTU", "DTE", "DTUswap", "DTEDTU", "DTUswap", "DTE", "DTE", "DTE", "DTE"], "lfc": [1.5, 2, -1, 1, np.nan, -3, np.nan, 1, 1, 1, -1],
                       "isoform": np.array([None, tx[4], tx[5], None, ";".join(tx[6:8]), tx[9], ";".join(tx[9:11]), None, None, None, None], dtype=object)})
    set_seed(41)
    r3c = st(["A", "A", "B", "B", "C", "C"], de=d3)
    L = r3c.lfc.to_numpy(); V = r3c.lfcVsFirst.to_numpy()
    B = blc["Baseline"].to_numpy()
    m3 = B.reshape(-1, 1) * 2 ** L
    dl = r3c.design["lfc"].to_numpy()
    assert allEqual(L[0:3, :], np.tile([-0.75, 0.75, -0.75], (3, 1)))
    assert allEqual(V[0:3, 0], np.repeat(1.5, 3)) and (V[0:3, 1] == 0).all()
    assert allEqual(L[4, 0:2], [-1, 1]) and (L[[3, 5], 0] == 0).all() and allEqual(V[3:6, 0], [0, 2, 0])
    assert allEqual(m3[3:6, 2].sum(), m3[3:6, 0].sum())
    assert allEqual(np.log2(odds(m3[5, 2] / m3[3:6, 2].sum()) / odds(m3[5, 0] / m3[3:6, 0].sum())), -1)
    assert allEqual(dl[4], np.log2(B[7] / B[6])) and allEqual(V[6:9, 1], [dl[4], -dl[4], 0])
    assert allEqual(dl[6], np.log2(B[10] / (2 ** 1.5 * B[9]))) and allEqual(V[9:12, 1], [dl[6], -dl[6], 0])
    assert allEqual(L[12:15, :], np.tile([-0.5, 0.5, 0.5], (3, 1))) and allEqual(L[15:18, :], np.tile([0, 1, -1], (3, 1)))
    assert allEqual(V[12:18, :], np.column_stack([np.repeat(1, 6), np.repeat([1, -1], 3)]))
    assert (L[18:, :] == 0).all() and (V[18:, :] == 0).all() and list(r3c.deVsFirst.sum(axis=0)) == [14, 13]
    set_seed(42)
    nb = 20000
    bbig = pd.DataFrame({"TranscriptID": [f"t{i}" for i in range(1, nb + 1)], "GeneID": [f"g{i}" for i in range(1, nb + 1)], "Baseline": rexp(nb)})
    rc = simTPM(bbig, group=["A", "A", "B", "B"], de=dict(DTE=dict(prop=0.3, lfc=1)), params=simParams(var=trigamma(20)))
    shift_ref = np.log2(np.sum(rc.baseline["Baseline"].to_numpy() * 2 ** rc.lfcVsFirst["B"].to_numpy()))
    assert abs(np.log2(rc.size["B"] / rc.size["A"])) < 0.02 and shift_ref > 0.07


def test_unequal_and_unordered_groups(base):
    st = base["st"]
    set_seed(12)
    g = pd.Categorical(["B", "A", "B", "B", "A", "B"], categories=["A", "B"])
    res2 = st(g, de=DE1)
    assert res2.tpm.shape[1] == 6 and not res2.tpm.isna().any().any()
    assert list(res2.tpm.columns) == ["B_rep1", "A_rep1", "B_rep2", "B_rep3", "A_rep2", "B_rep4"] and list(res2.mean.columns) == ["A", "B"]
    err_na = errmsg(lambda: st(["A", None]))
    err_1 = errmsg(lambda: st(["A", "A"]))
    assert grepl("must not contain NA", err_na) and grepl("at least two levels", err_1)


def test_N_group_engine_3_groups(base):
    st, make_bl, contigs = base["st"], base["make_bl"], base["contigs"]
    set_seed(31)
    r3 = st(GRP3, de=DE1)
    assert r3.tpm.shape[1] == 6 and r3.mean.shape[1] == 3 and not r3.tpm.isna().any().any()
    assert list(r3.deVsFirst.columns) == ["B", "C"] and (r3.deVsFirst.dtypes == bool).all()
    assert (r3.deVsFirst.sum(axis=0) > 0).all() and (r3.design["level"].value_counts() == 12).all()
    set_seed(32)
    bb = make_bl(runif(len(contigs), 1, 100))
    r3n = st(["A", "B", "C"], baseline=bb, de={})
    for g in range(3):
        assert allEqual(r3n.mean.iloc[:, g] / 1e6, bb["Baseline"]) and not r3n.deVsFirst.any().any() and (r3n.gene_status == "Null").all().all()


def test_baseline_injection(base):
    st, make_bl, contigs = base["st"], base["make_bl"], base["contigs"]
    set_seed(21)
    b = make_bl(runif(len(contigs), 1, 1000))
    sim_b = lambda bl: st(["A", "A", "B", "B"], baseline=bl, de={})
    resb = sim_b(b)
    for g in range(2):
        assert allEqual(resb.mean.iloc[:, g] / 1e6, b["Baseline"])
    o = sample(len(b))
    resb2 = sim_b(b.iloc[o - 1])
    assert list(resb2.tpm.index) == list(b["TranscriptID"].to_numpy()[o - 1])
    assert allEqual(resb2.mean.loc[b["TranscriptID"]], resb.mean)
    err = errmsg(lambda: sim_b(b[["TranscriptID", "Baseline"]]))
    assert grepl("GeneID", err)
    bn = b.copy(); bn.loc[0, "Baseline"] = -1
    err = errmsg(lambda: sim_b(bn))
    assert grepl("non-negative", err)


def test_DE_case_registry(base):
    st = base["st"]
    registerCase("BIG", eligible=lambda B: rb.sum(B) > 0, effect=lambda B, lfc, a: 4 * B)
    try:
        assert "BIG" in caseNames()
        set_seed(3)
        rbig = st(["A", "B"], de=dict(BIG=dict(prop=0.2)))
        assert (rbig.design["case"] == "BIG").all() and len(rbig.design) == 5 and _getCase("BIG")["centre"] is False
        assert (rbig.lfcVsFirst["B"][rbig.deVsFirst["B"]] == 2).all() and (rbig.lfc["A"] == 0).all()
        assert is_error(lambda: registerCase("Null", lambda B: True, lambda B, l, a: B))
    finally:
        del design._cases["BIG"]


def test_simParams_and_gene_wise_factor():
    d0 = simParams()
    assert isinstance(d0, sirat.params.SimParams) and d0.dist == "invchisq" and allEqual(d0.mean, np.log(0.04)) and allEqual(d0.var, trigamma(5))
    assert d0.trend == "null" and d0.unit == "transcript" and d0.k == 1 and d0.noisy is None
    for bad in [dict(var=-1), dict(k=0), dict(mean=np.nan), dict(trend="x"), dict(unit="exon"), dict(noisy=0)]:
        assert is_error(lambda: simParams(**bad))
    set_seed(5)
    for dd in ("invchisq", "lognormal"):
        dl = engine._delta(simParams(dist=dd, var=0.3), 200000)
        assert abs(np.mean(np.log(dl))) < 0.01 and abs(np.var(np.log(dl), ddof=1) - 0.3) < 0.01

    def skew(x):
        return np.mean((x - x.mean()) ** 3) / np.mean((x - x.mean()) ** 2) ** 1.5
    s0 = engine._invchisqSkewness(0.3)
    assert abs(skew(np.log(engine._delta(simParams(var=0.3), 200000))) - s0) < 0.05
    for s in (-1, 0, 1, None):
        ld = np.log(engine._delta(simParams(dist="PTIII", var=0.3, skewness=s), 200000))
        assert abs(np.mean(ld)) < 0.01 and abs(np.var(ld, ddof=1) - 0.3) < 0.01 and abs(skew(ld) - (s0 if s is None else s)) < 0.05
    assert simParams().skewness is None and (engine._delta(simParams(dist="PTIII", var=0), 10) == 1).all() and is_error(lambda: simParams(skewness=[1, 2]))
    assert (engine._delta(simParams(var=0), 10) == 1).all() and abs(2 * engine._trigammaInverse(trigamma(5)) - 10) < 1e-8


def test_simTPM_biological_variation(base):
    blc, contigs = base["blc"], base["contigs"]
    n = len(blc)
    set_seed(71)
    rg = simTPM(blc, G4, de={}, params=simParams(unit="gene"))
    phi = rg.phi.to_numpy()
    assert (pd.Series(phi[:, 0]).groupby(contigs["GeneID"].to_numpy()).nunique() == 1).all() and (phi == phi[:, [0]]).all()
    rt = simTPM(blc, G4, de={}, params=simParams(unit="transcript"))
    assert len(np.unique(rt.phi.to_numpy()[:, 0])) == n
    rm = simTPM(blc, G4, de={}, params=simParams(mean=pd.Series({"B": np.log(0.09), "A": np.log(0.01)}), k=3, noisy=4))
    p = rm.phi.to_numpy()
    assert allEqual(p[:, 2] / p[:, 0], np.repeat(9, n)) and allEqual(p[:, 3] / p[:, 2], np.repeat(3, n))
    ri = simTPM(blc, G4, de={}, library_size=1e4, params=simParams(var=0, trend="inverse"))
    mu = 1e4 * blc["Baseline"].to_numpy()
    assert allEqual(ri.phi.to_numpy()[:, 0], 0.04 * (1 + 1 / mu)) and np.array_equal(ri.library_size, np.repeat(1e4, 4))
    err_el = errmsg(lambda: simTPM(blc.iloc[:, 0:3], G4, de={}, params=simParams(trend="inverse")))
    assert grepl("EffectiveLength", err_el)
    assert np.array_equal(simTPM(blc, G4, de={}, library_size=np.arange(1, 5) * 1e6).library_size, np.arange(1, 5) * 1e6)
    err_ls = errmsg(lambda: simTPM(blc, G4, de={}, library_size=[1, 2]))
    assert grepl("one per sample", err_ls)
    err_r0 = errmsg(lambda: simTPM(blc, G4, de={}, library_size=0.4))
    assert grepl("round to a whole number", err_r0)


def test_DE_genes_are_chosen_among_expressed_genes(base):
    blc, contigs = base["blc"], base["contigs"]
    bz = blc.copy()
    gid = contigs["GeneID"].to_numpy()
    silent = np.isin(gid, rb.unique(gid)[0:5])
    bz.loc[silent, "Baseline"] = 0
    bz["Baseline"] = bz["Baseline"] / bz["Baseline"].sum()
    set_seed(81)
    rz = simTPM(bz, G4, de=dict(DTU=dict(prop=1), DTE=dict(prop=0.5)))
    assert (rz.gene_status["B"][silent] == "Null").all() and not rz.design["GeneID"].isin(gid[silent]).any()
    assert (rz.design["case"] == "DTU").sum() == 10 and (rz.design["case"] == "DTE").sum() == 10
    err_n = errmsg(lambda: simTPM(bz, G4, de=dict(DTU=dict(prop=1), DTEDTU=dict(prop=0.1))))
    assert grepl("1 'DTEDTU' genes are needed but only 0", err_n)


@pytest.mark.skipif(not FIT_TESTS, reason="abundance model fits skipped; set SIRAT_TEST_FITS=true to run them")
def test_abundance_models():
    th = np.array([0.5, -4, np.log(2), 7, np.log(2)])
    pk = abm._abPMF("LN2", th)
    assert abs(np.sum(pk["low"]) + 1 - abm._abCDF["LN2"](np.log(1000.5), th) - 1) < 1e-4
    set_seed(91)
    u = runif(4000); a1 = rnorm(4000, -1, 1.5); a2 = rnorm(4000, 5, 1)
    yy = np.where(u < 0.6, a1, a2)
    kk = rpois(4000, np.exp(yy))
    for m in ("LN2", "Zipf"):
        fm = abm._abFit(m, kk)
        assert fm.model == m and np.isfinite(fm.logLik) and len(fm.par) == len(abm._abStart[m][0])
    f2 = abm._abFit("LN2", kk)
    pp = np.asarray(f2.par, dtype=float)
    if pp[1] > pp[3]: pp = np.array([-pp[0], pp[3], pp[4], pp[1], pp[2]])
    assert abs(1 / (1 + np.exp(-pp[0])) - 0.6) < 0.05 and abs(pp[3] - 5) < 0.2
    lam = abm._abPost(f2, kk)
    big = kk > 200
    assert len(lam) == 4000 and (lam >= 0).all() and np.max(np.abs(np.log(lam[big] / kk[big]))) < 0.3
    for m in ("LN2", "Zipf"):
        fm = abm._abFit(m, kk)
        yd = abm._abDraw(fm, 100000)
        assert abs(np.mean(yd > 2) - (1 - abm._abCDF[m](2, fm.par))) < 0.01


def test_makeBaseline_observed_and_protein_coding(tmpd):
    root1 = tempfile(tmpd, "salmon1-")
    write_quant(os.path.join(root1, "s1", "quant.sf"), NM1, [30, 10, 60, 0], EL1)
    b1 = makeBaseline(root1, dist="observed")
    root0 = tempfile(tmpd, "salmon0-")
    write_quant(os.path.join(root0, "s1", "quant.sf"), NM1[0:2], [30, 10], EL1[0:2])
    err0 = errmsg(lambda: makeBaseline(root0, dist="observed"))
    assert isinstance(err0, str) and grepl("at least 2 genes", err0)
    assert list(b1.columns) == ["TranscriptID", "GeneID", "Baseline", "EffectiveLength"] and list(b1["TranscriptID"]) == ["T1", "T2", "T3", "T4"]
    assert list(b1["GeneID"]) == ["G1", "G1", "G2", "G3"] and allEqual(b1["Baseline"], np.array([.3, .05, .2, 0]) / .55) and allEqual(b1["EffectiveLength"], EL1)
    b1p = makeBaseline(root1, dist="observed", set="protein_coding")
    assert list(b1p["TranscriptID"]) == ["T1", "T3", "T4"] and allEqual(b1p["Baseline"], [2 / 3, 1 / 3, 0])
    write_quant(os.path.join(root1, "s2", "quant.sf"), NM1, [10, 10, 0, 0], EL1)
    b2 = makeBaseline(root1, dist="observed")
    pg = (np.array([.4, .6]) + np.array([1, 0])) / 2
    tau = np.array([pg[0] * 40 / 60 / 100, pg[0] * 20 / 60 / 200, pg[1] / 300, 0])
    assert allEqual(b2["Baseline"], tau / tau.sum())
    nm3 = ["T1|G1|-|-|-|-|1|protein_coding|", "T2|G1|-|-|-|-|1|protein_coding|", "T3|G1|-|-|-|-|1|retained_intron|", "T4|G2|-|-|-|-|1|protein_coding|"]
    root3 = tempfile(tmpd, "salmon3-")
    write_quant(os.path.join(root3, "s1", "quant.sf"), nm3, [0, 0, 50, 50], [100] * 4)
    b3 = makeBaseline(root3, dist="observed", set="protein_coding")
    assert allEqual(b3["Baseline"], [.25, .25, .5])
    root5 = tempfile(tmpd, "salmon5-")
    write_quant(os.path.join(root5, "s1", "quant.sf"), NM1, [30, 10, 60, 5], [100, 0, 300, 100])
    b5 = makeBaseline(root5, dist="observed")
    assert np.isfinite(b5["Baseline"]).all() and b5["Baseline"][1] == 0 and allEqual(b5["Baseline"].sum(), 1)
    b6 = makeBaseline(root1, dist="observed", set="protein_coding", assembly="mm39", release="NO-SUCH-RELEASE", cache=tempfile(tmpd, "nocache-"))
    assert list(b6["TranscriptID"]) == ["T1", "T3", "T4"]
    assert is_error(lambda: makeBaseline(root1, dist="nope"))
    write_quant(os.path.join(root1, "s2", "quant.sf"), NM1[0:3], [1, 1, 1], EL1[0:3])
    err2 = errmsg(lambda: makeBaseline(root1))
    assert grepl("same transcript set", err2)
    empty = tempfile(tmpd, "empty-"); os.makedirs(empty)
    err3 = errmsg(lambda: makeBaseline(empty))
    assert grepl("no 'quant.sf'", err3)
    rootV = tempfile(tmpd, "salmonV-")
    write_quant(os.path.join(rootV, "s1", "quant.sf"), NM1, [30, 10, 60, 0], EL1)
    write_quant(os.path.join(rootV, "s2", "quant.sf"), NM1, [10, 10, 5, 3], EL1)
    bv = makeBaseline([os.path.join(rootV, "s1"), os.path.join(rootV, "s2", "quant.sf")], dist="observed")
    assert bv.equals(makeBaseline(rootV, dist="observed")) and not bv.equals(makeBaseline(os.path.join(rootV, "s1"), dist="observed"))
    err_v = errmsg(lambda: makeBaseline([rootV, tempfile(tmpd)], dist="observed"))
    assert grepl("does not exist", err_v)
    fake = tempfile(tmpd, "fake-release-"); os.makedirs(fake)
    with open(os.path.join(fake, "GSE227748-Basal-gencodeM39.rds"), "w") as f: f.write("not a quantification\n")
    old = baselineTx.options["baselineURL"]
    baselineTx.options["baselineURL"] = "file://" + fake
    fcache = tempfile(tmpd, "sirat-cache-")
    try:
        err_md5 = errmsg(lambda: makeBaseline(dist="observed", assembly="mm39", cache=fcache))
    finally:
        baselineTx.options["baselineURL"] = old
    assert grepl("md5 mismatch", err_md5) and not os.path.exists(os.path.join(fcache, "GSE227748-Basal-gencodeM39.rds"))


@pytest.mark.skipif(not os.environ.get("SIRAT_BASELINE_URL"), reason="set SIRAT_BASELINE_URL to test the built-in baselines (downloads)")
def test_makeBaseline_builtin_baselines(tmpd, monkeypatch):
    monkeypatch.setitem(baselineTx.options, "baselineURL", os.environ["SIRAT_BASELINE_URL"])
    monkeypatch.setenv("XDG_CACHE_HOME", tempfile(tmpd, "sirat-cache-"))
    bb = makeBaseline(dist="observed", release="49")
    assert len(bb) == 181852 and bb["GeneID"].nunique() == 34816 and allEqual(bb["Baseline"].sum(), 1) and bb["TranscriptID"].str.match("^ENST").all()
    assert len(makeBaseline(dist="observed", release="49", set="protein_coding")) < len(bb) and makeBaseline(dist="observed", release=49).equals(bb)
    for r in ("48", "50"):
        br = makeBaseline(dist="observed", release=r)
        assert allEqual(br["Baseline"].sum(), 1) and br["TranscriptID"].str.match("^ENST").all()
    assert makeBaseline(dist="observed").equals(br)
    for r in ("M38", "M39"):
        bm = makeBaseline(dist="observed", assembly="mm39", release=r)
        assert allEqual(bm["Baseline"].sum(), 1) and bm["TranscriptID"].str.match("^ENSMUST").all()
    assert makeBaseline(dist="observed", assembly="mm39").equals(bm)
    for a in (dict(release="47"), dict(release="M39"), dict(assembly="mm39", release="39")):
        err_b = errmsg(lambda: makeBaseline(dist="observed", **a))
        assert grepl("no built-in quantification .*available:", err_b)


def test_makeBaseline_GT_and_EB_LN2_Zipf_with_SIRAT_TEST_FITS(tmpd):
    set_seed(101)
    ng = 300
    gidS = np.repeat([f"G{i:03d}" for i in range(1, ng + 1)], 2)
    tidS = [f"T{i:04d}" for i in range(1, len(gidS) + 1)]
    nmS = ["|".join([t, g, "-", "-", "-", "-", "500", ty, ""]) for t, g, ty in zip(tidS, gidS, ["protein_coding", "retained_intron"] * ng)]
    u = runif(ng); a1 = rnorm(ng, -1, 1.5); a2 = rnorm(ng, 5, 1)
    lamg = np.exp(np.where(u < 0.6, a1, a2))
    lamg[0:30] = 0
    rootS = tempfile(tmpd, "salmonS-")
    readsS = {}
    for s in ("s1", "s2"):
        readsS[s] = rpois(len(tidS), np.repeat(lamg, 2) * np.tile([0.8, 0.2], ng))
        write_quant(os.path.join(rootS, s, "quant.sf"), nmS, readsS[s], [400] * len(tidS))
    gtot = pd.Series(readsS["s1"] + readsS["s2"]).groupby(gidS).sum()
    big = gtot.index[gtot > 400]
    for d in ["observed", "GT"] + (["EB", "LN2", "Zipf"] if FIT_TESTS else []):
        set_seed(1)
        bd = makeBaseline(rootS, dist=d)
        gs = bd["Baseline"].groupby(bd["GeneID"]).sum()
        assert len(bd) == len(tidS) and allEqual(bd["Baseline"].sum(), 1) and (bd["Baseline"] >= 0).all()
        assert (gs[(gtot == 0).to_numpy()] == 0).all() and (gs[(gtot > 0).to_numpy()] > 0).all()
        if d in ("GT", "EB"):
            obs = makeBaseline(rootS, dist="observed")["Baseline"].groupby(bd["GeneID"]).sum()
            assert np.max(np.abs(np.log(gs[big] / obs[big]))) < 0.2
        set_seed(1)
        assert makeBaseline(rootS, dist=d).equals(bd)


def test_Good_Turing_base_R():
    set_seed(52)
    gtc = rpois(500 * 3, np.tile(2 ** rnorm(500, 2, 2), 3)).reshape(500, 3, order="F").astype(float)
    assert (gtc == 0).any()
    p = baselineGene._goodTuringProportions(gtc)
    assert (np.abs(p.sum(axis=0) - 1) < 1e-8).all()
    P0 = np.sum(p[gtc[:, 0] == 0, 0])
    assert allEqual(P0, np.sum(gtc[:, 0] == 1) / np.sum(gtc[:, 0]))


def test_GENCODE_reference_internals(tmpd):
    gtf_lines = ["##description: test", gtf_row("gene", 'gene_id "G1";'), gtf_row("transcript", 'gene_id "G1"; transcript_id "ENSMUST00000000001.5"; transcript_type "protein_coding";'), gtf_row("exon", 'gene_id "G1"; transcript_id "ENSMUST00000000001.5";'),
                 gtf_row("transcript", 'gene_id "G2"; transcript_id "ENSMUST00000000002.3"; transcript_type "lncRNA";'), gtf_row("transcript", 'gene_id "G3"; transcript_id "ENSMUST00000000003.1"; transcript_type "miRNA";')]
    refcache = seed_cache(tmpd, gtf_lines)
    all_tx = gencode._gencodeTable("mm39", "TEST", refcache)["TranscriptID"]
    assert set(all_tx) == {"ENSMUST00000000001.5", "ENSMUST00000000002.3", "ENSMUST00000000003.1"}
    tsv = os.path.join(refcache, "gencode.vTEST.annotation.txids.tsv.gz")
    assert os.path.exists(tsv) and "GeneID" in pd.read_csv(tsv, sep="\t").columns
    plain = tempfile(tmpd, fileext=".gtf")
    with open(plain, "w") as f: f.write("\n".join(gtf_lines) + "\n")
    gz = tempfile(tmpd, fileext=".gtf.gz")
    with gzip.open(gz, "wt") as f: f.write("\n".join(gtf_lines) + "\n")
    assert gencode._parseGTFtable(plain).equals(gencode._parseGTFtable(gz))
    assert gencode._gencodeURL("mm39", "M36") == "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M36/gencode.vM36.annotation.gtf.gz"
    assert gencode._gencodeURL("hg38", "47") == "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/gencode.v47.annotation.gtf.gz"
    err_rel = errmsg(lambda: gencode._gencodeGTF("mm39", None, refcache))
    assert grepl("specify the GENCODE 'release'", err_rel)


def test_makeBaseline_canonical_and_MANE(tmpd):
    tagcache = seed_cache(tmpd, TAG_LINES, assembly="hg38")
    tt = gencode._gencodeTable("hg38", "TEST", tagcache)
    assert list(tt["canonical"]) == [True, False, True, True] and list(tt["MANE"]) == [True, False, False, False]
    root4 = tempfile(tmpd, "salmon4-")
    write_quant(os.path.join(root4, "s1", "quant.sf"), NM1, [30, 10, 60, 0], EL1)
    bc = makeBaseline(root4, dist="observed", set="canonical", assembly="hg38", release="TEST", cache=tagcache)
    assert list(bc["TranscriptID"]) == ["T1", "T3", "T4"] and allEqual(bc["Baseline"], [2 / 3, 1 / 3, 0])
    bm = makeBaseline(root4, dist="observed", set="MANE", assembly="hg38", release="TEST", cache=tagcache)
    assert list(bm["TranscriptID"]) == ["T1"] and allEqual(bm["Baseline"], 1)
    err_g = errmsg(lambda: makeBaseline(root4, set="canonical"))
    assert grepl("needs 'assembly' and 'release'", err_g)
    nomane = seed_cache(tmpd, TAG_LINES[1:], assembly="mm39")
    err_m = errmsg(lambda: makeBaseline(root4, set="MANE", assembly="mm39", release="TEST", cache=nomane))
    assert grepl("no transcripts in set 'MANE'", err_m)
    moved = seed_cache(tmpd, [x.replace('"T3"', '"T3x"', 1) for x in TAG_LINES])
    r = warns(lambda: makeBaseline(root4, dist="observed", set="canonical", assembly="mm39", release="TEST", cache=moved))
    assert list(r["value"]["TranscriptID"]) == ["T1", "T4"]
    assert any(grepl("1 of 4 salmon transcripts are not in GENCODE mm39 release TEST", w) for w in r["warnings"])
    assert any(grepl(r"1 gene\(s\) have no 'canonical' transcript", w) for w in r["warnings"])
    none = seed_cache(tmpd, [re.sub(r'"T([0-9])"', r'"X\1"', x) for x in TAG_LINES])
    err_none = errmsg(lambda: makeBaseline(root4, dist="observed", set="canonical", assembly="mm39", release="TEST", cache=none))
    assert grepl("none of the 4 salmon transcripts are in GENCODE", err_none)
    root7 = tempfile(tmpd, "salmon7-")
    write_quant(os.path.join(root7, "s1", "quant.sf"), ["T1", "T2", "T3", "T4"], [30, 10, 60, 20], EL1)
    r7 = warns(lambda: makeBaseline(root7, dist="observed", assembly="mm39", release="TEST", cache=moved))
    assert list(r7["value"]["GeneID"]) == ["G1", "G1", "T3", "G3"] and len(r7["warnings"]) == 1
    t2g = pd.DataFrame({0: ["T1", "T2", "T3", "T4"], 1: ["G1", "G1", "G2", "G3"]})
    r8 = warns(lambda: makeBaseline(root7, dist="observed", set="protein_coding", assembly="mm39", release="TEST", cache=moved, tx2gene=t2g))
    assert list(r8["value"]["TranscriptID"]) == ["T1", "T4"] and len(r8["warnings"]) == 1


def _revcomp(x):
    return x.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def _bg_draws():
    """R 456-474: the random sequences of the background section"""
    set_seed(11)
    bg_chr = dict(chr1=rand_seq(14000), chrM=rand_seq(2000), chr2=rand_seq(10000))
    rdna = rand_seq(1300)
    return bg_chr, rdna


@pytest.fixture(scope="module")
def bg(tmpd):
    """R 456-478: the genome, GTF cache and background FASTA of the backgroundSequences section"""
    bg_chr, rdna = _bg_draws()
    bg_chr["chr1"] = bg_chr["chr1"][:6000] + "N" * 50 + bg_chr["chr1"][6050:]
    bg_genome = tempfile(tmpd, fileext=".fa.gz")
    with gzip.open(bg_genome, "wt") as con:
        for ch, s in bg_chr.items():
            s = s[:2000] + s[2000:2500].lower() + s[2500:]
            con.write(f">{ch} test\n" + "".join(s[i:i + 60] + "\n" for i in range(0, len(s), 60)))

    def bg_g(chr_, feature, s, e, strand, attrs):
        return "\t".join([chr_, "HAVANA", feature, str(s), str(e), ".", strand, ".", attrs])

    def bg_gene(chr_, s, e, strand, id_, type_, name):
        return bg_g(chr_, "gene", s, e, strand, f'gene_id "{id_}"; gene_type "{type_}"; gene_name "{name}";')

    def bg_tx(chr_, s, e, strand, gid, tid):
        return bg_g(chr_, "transcript", s, e, strand, f'gene_id "{gid}"; transcript_id "{tid}"; transcript_type "x";')
    bg_cache = seed_cache(tmpd, ["##background fixture", bg_gene("chr1", 1001, 4000, "+", "G1.1", "protein_coding", "g1"), bg_tx("chr1", 1001, 4000, "+", "G1.1", "T1.1"), bg_tx("chr1", 1501, 3000, "+", "G1.1", "T1.2"), bg_gene("chr1", 8001, 11000, "-", "G2.1", "protein_coding", "g2"), bg_tx("chr1", 8001, 11000, "-", "G2.1", "T2.1"),
                                 bg_gene("chr2", 2001, 5000, "+", "G3.1", "lncRNA", "g3"), bg_tx("chr2", 2001, 5000, "+", "G3.1", "T3.1"), bg_gene("chr2", 7001, 7120, "-", "G4.1", "rRNA", "g4"), bg_gene("chr2", 9001, 9100, "+", "G5.1", "rRNA_pseudogene", "g5"), bg_gene("chrM", 101, 1000, "+", "G6.1", "Mt_rRNA", "g6")], assembly="hg38", release="TEST")
    with open(os.path.join(bg_cache, "U13369.1_1-13314.fa"), "w") as f: f.write(">U13369.1 test\n" + rdna + "\n")
    bgf = tempfile(tmpd, fileext=".fa.gz")
    ret = backgroundSequences(bg_genome, bgf, "hg38", "TEST", segments=10, segment_length=500, cache=bg_cache)
    x = read_lines(bgf)
    hd = [re.sub("^>", "", y) for y in x if y.startswith(">")]
    sq_names = [re.sub(" .*", "", h) for h in hd[1:]]
    sq_vals = [y for y in x if not y.startswith(">")]
    return dict(bg_chr=bg_chr, rdna=rdna, bg_genome=bg_genome, bg_cache=bg_cache, bgf=bgf, ret=ret, x=x, hd=hd, sq_names=sq_names, sq_vals=sq_vals)


def test_backgroundSequences_records_strands_intergenic_segments_45S_shares_line(tmpd, bg):
    bg_chr, hd, x = bg["bg_chr"], bg["hd"], bg["x"]
    assert bg["ret"] == bg["bgf"]
    sq = dict(zip(bg["sq_names"], bg["sq_vals"]))
    assert hd[0] == "#shares intronic=0.05 intergenic=0.002 rRNA=0.004" and len(bg["sq_vals"]) == len(hd) - 1
    assert [h for h in hd if h.startswith("intronic")] == ["intronic.G1.1 g1 chr1:1001-4000:+ T1.1,T1.2", "intronic.G2.1 g2 chr1:8001-11000:- T2.1"]
    assert sq["intronic.G1.1"] == bg_chr["chr1"][1000:4000] and sq["intronic.G2.1"] == _revcomp(bg_chr["chr1"][8000:11000])
    assert [h for h in hd if h.startswith("rRNA")] == ["rRNA.U13369.1 RNA45S U13369.1:1-13314:+"] and sq["rRNA.U13369.1"] == bg["rdna"]
    ig = [h for h in hd if h.startswith("intergenic")]
    pos = [re.match(r"^intergenic\.(chr[0-9]+)\.([0-9]+) (chr[0-9]+):([0-9]+)-([0-9]+)$", h) for h in ig]
    assert all(p is not None for p in pos)
    ch = [p.group(1) for p in pos]; st = np.array([int(p.group(2)) for p in pos]); en = np.array([int(p.group(5)) for p in pos])
    gaps = pd.DataFrame({"chr": ["chr1", "chr2", "chr2"], "s": [4001, 5001, 7121], "e": [8000, 7000, 9000]})
    inside = [((gaps["chr"] == c) & (gaps["s"] <= a) & (gaps["e"] >= b)).any() for c, a, b in zip(ch, st, en)]
    assert 7 <= len(ig) < 10 and (en - st + 1 == 500).all() and all(inside)
    assert [sq[re.sub(" .*", "", h)] for h in ig] == [bg_chr[c][a - 1:b] for c, a, b in zip(ch, st, en)]
    assert not any(re.search("[^ACGT]", s) for s in bg["sq_vals"])
    bgf2 = tempfile(tmpd, fileext=".fa.gz")
    backgroundSequences(bg["bg_genome"], bgf2, "hg38", "TEST", intronic=0.3, intergenic=0, rRNA=0.02, gene_types=["protein_coding", "lncRNA"], segments=10, segment_length=500, cache=bg["bg_cache"])
    x2 = read_lines(bgf2)
    assert x2[0] == ">#shares intronic=0.3 intergenic=0 rRNA=0.02" and "intronic.G3.1" in [re.sub(r"^>(\S+).*", r"\1", y) for y in x2]
    bgf3 = tempfile(tmpd, fileext=".fa.gz")
    backgroundSequences(bg["bg_genome"], bgf3, "hg38", "TEST", segments=10, segment_length=500, cache=bg["bg_cache"])
    assert read_lines(bgf3) == x
    err_sh = errmsg(lambda: backgroundSequences(bg["bg_genome"], tempfile(tmpd), "hg38", "TEST", intronic=0.9, intergenic=0.1, cache=bg["bg_cache"]))
    assert grepl("less than 1", err_sh)



@pytest.fixture(scope="module")
def fq1(tmpd, bg):
    S = {}
    _bg_draws()
    fa = tempfile(tmpd, fileext=".fa")
    ids = make_synth_fasta(fa, n_multi=15, n_single=10)
    ctg = _readFasta(fa)
    keep = ctg["TranscriptID"].isin(ids[0:50]).to_numpy()
    blf = pd.DataFrame({"TranscriptID": ctg["TranscriptID"][keep], "GeneID": ctg["GeneID"][keep], "Baseline": runif(int(keep.sum())), "EffectiveLength": 400.0}).reset_index(drop=True)
    dest = tempfile(tmpd, "sirat-smoke-")
    set_seed(7)
    tp = simTPM(blf, group=["A", "A", "B", "B"], de=DE1, library_size=2000)
    files = simFASTQ(tp, transcript_file=fa, output_dir=dest)
    S["files_exist"] = all(os.path.exists(f) for f in files.values())
    S.update(ctg=ctg, keep=keep, tp=tp, files=files, dest=dest)
    S["counts"] = read_delim(files["counts"])
    S["nfastq"] = len([f for f in os.listdir(dest) if f.endswith("fastq.gz")])
    S["lf"] = read_delim(files["lfc"]); S["tsf"] = read_delim(files["transcript"])
    S["gsf"] = read_delim(files["gene"]); S["dsf"] = read_delim(files["design"])
    S["tpm_file"] = read_delim(files["tpm"])
    r1 = sorted(f for f in os.listdir(dest) if re.search(r"_R1\.fastq\.gz$", f))[0]
    S["r1_line2"] = read_lines(os.path.join(dest, r1))[1]
    S["err_tp"] = errmsg(lambda: simFASTQ([], transcript_file=fa, output_dir=dest))
    bad = pd.concat([blf, pd.DataFrame({"TranscriptID": ["NOPE"], "GeneID": ["G0"], "Baseline": [1.0], "EffectiveLength": [400.0]})], ignore_index=True)
    tpb = simTPM(bad, group=["A", "B"], de={})
    S["err_fa"] = errmsg(lambda: simFASTQ(tpb, transcript_file=fa, output_dir=tempfile(tmpd)))
    tpl = simTPM(blf, group=["A", "B"], de={}, library_size=[1000, 3000])
    dl = tempfile(tmpd, "sirat-ls-")
    S["cl"] = read_delim(simFASTQ(tpl, transcript_file=fa, output_dir=dl)["counts"])
    S["tg"] = read_delim(files["targets"])
    dx = tempfile(tmpd, "sirat-extra-")
    set_seed(3)
    fx = simFASTQ(tp, transcript_file=fa, output_dir=dx, degradation_rate=0.05, duplication_rate=0.3, optical_duplication_rate=0.05, umi_length=8)
    S.update(fx=fx, dx=dx, fx_exist=all(os.path.exists(f) for f in fx.values()))
    S["nm"] = read_delim(fx["nmolecules"]); S["no"] = read_delim(fx["nobserved"])
    S["tgx"] = read_delim(fx["targets"])
    bfa = tempfile(tmpd, fileext=".fa")
    lines = []
    for h in (">T1.1|G1.1|x|x|T1-201|g1|1500|protein_coding|", ">T1.2|G1.1|x|x|T1-202|g1|1500|protein_coding|", ">T2.1|G2.1|x|x|T2-201|g2|1500|protein_coding|"):
        lines += [h, rand_seq(1500)]
    with open(bfa, "w") as f: f.write("\n".join(lines) + "\n")
    btp = simTPM(pd.DataFrame({"TranscriptID": ["T1.1", "T1.2", "T2.1"], "GeneID": ["G1.1", "G1.1", "G2.1"], "Baseline": [1.0, 2, 3]}), group=["A", "B"], de={}, library_size=[3000, 4000])
    db = tempfile(tmpd, "sirat-bg-")
    set_seed(5)
    fb = simFASTQ(btp, transcript_file=bfa, output_dir=db, background=bg["bgf"])
    S["fb"] = fb
    S["fb_bg_exists"] = "background" in fb and os.path.exists(fb["background"])
    S["bt"] = read_delim(fb["background"])
    S["cb"] = read_delim(fb["counts"])
    S["dest_bg_exists"] = os.path.exists(os.path.join(dest, "background.tsv.gz"))
    make_synth_fasta(fa, n_multi=12, n_single=6)
    ctg2 = _readFasta(fa)
    set_seed(99)
    tp2 = simTPM(pd.DataFrame({"TranscriptID": ctg2["TranscriptID"], "GeneID": ctg2["GeneID"], "Baseline": runif(len(ctg2))}), group=["A", "A", "B", "B"], de=DE1, library_size=1500)

    S["tp2"] = tp2

    def run_counts(nthreads):
        d = tempfile(tmpd, "sirat-rep-")
        set_seed(99)
        f = simFASTQ(tp2, transcript_file=fa, output_dir=d, nthreads=nthreads)
        return read_delim(f["counts"])
    S["rc1"] = run_counts(1); S["rc2"] = run_counts(2)
    dm = tempfile(tmpd, "sirat-again-")
    set_seed(12)
    fm = simFASTQ(tp2, transcript_file=fa, output_dir=dm)
    r1m = os.path.join(dm, read_delim(fm["targets"])["R1"][0])
    with open(r1m, "w") as fh:
        fh.write("old\n")
    S["msg_again"] = msgs(lambda: simFASTQ(tp2, transcript_file=fa, output_dir=dm))["msg"]
    with gzip.open(r1m, "rt") as fh:
        S["r1m_lines"] = sum(1 for _ in fh)
    dw = tempfile(tmpd, "sirat-whole-")
    set_seed(13)
    simFASTQ(tp2, transcript_file=fa, output_dir=dw, duplication_rate=0.3, umi_length=8)
    with open(os.path.join(dw, "notes.txt"), "w") as fh:
        fh.write("mine\n")
    md5 = lambda: {f: hashlib.md5(open(os.path.join(dw, f), "rb").read()).hexdigest() for f in sorted(os.listdir(dw))}
    before = md5()
    tp3 = copy.copy(tp2)
    tp3.library_size = np.full(len(tp2.library_size), 900.0)
    tpx = copy.copy(tp3)
    tpx.library_size = tp3.library_size.copy()
    tpx.library_size[3] = np.nan
    S["whole_err"] = errmsg(lambda: msgs(lambda: simFASTQ(tpx, transcript_file=fa, output_dir=dw)))
    S["whole_same"] = md5() == before
    S["whole_stage"] = [f for f in os.listdir(dw) if f.startswith(".simFASTQ")]
    os.remove(os.path.join(dw, "B_rep2_R2.fastq.gz"))
    os.mkdir(os.path.join(dw, "B_rep2_R2.fastq.gz"))
    files = lambda: {f: (None if os.path.isdir(os.path.join(dw, f)) else hashlib.md5(open(os.path.join(dw, f), "rb").read()).hexdigest()) for f in sorted(os.listdir(dw))}
    before2 = files()
    S["whole_dir_err"] = errmsg(lambda: msgs(lambda: simFASTQ(tp3, transcript_file=fa, output_dir=dw)))
    S["whole_same2"] = files() == before2
    os.rmdir(os.path.join(dw, "B_rep2_R2.fastq.gz"))
    S["whole_stage2"] = [f for f in os.listdir(dw) if f.startswith(".simFASTQ")]
    fn = msgs(lambda: simFASTQ(tp3, transcript_file=fa, output_dir=dw))["value"]
    S["whole_fn"] = fn
    S["whole_dir"] = os.path.realpath(dw)
    S["whole_left"] = sorted(os.listdir(dw))
    S["whole_targets"] = read_delim(fn["targets"])
    S["whole_counts"] = read_delim(fn["counts"])
    return S


def test_simFASTQ_smoke_FASTA_transcripts_outside_the_baseline_get_TPM_0(fq1):
    S = fq1
    tp, files, keep, ctg = S["tp"], S["files"], S["keep"], S["ctg"]
    assert S["files_exist"]
    counts = S["counts"]
    count_cols = [c for c in counts.columns if c not in ("TranscriptID", "Length", "GeneID")]
    assert list(counts["TranscriptID"]) == list(ctg["TranscriptID"]) and not counts[count_cols].isna().any().any()
    assert (counts[count_cols].sum(axis=0) == 2000).all() and (counts[count_cols][~keep] == 0).all().all() and S["nfastq"] == 8
    lf, tsf, gsf, dsf = S["lf"], S["tsf"], S["gsf"], S["dsf"]
    assert list(tsf.columns) == ["TranscriptID", "B"] and list(gsf.columns) == ["GeneID", "B"] and list(lf.columns) == ["TranscriptID", "Length", "GeneID", "B"]
    assert allEqual(lf["B"][keep], tp.lfcVsFirst["B"]) and lf["B"][~keep].isna().all()
    assert np.array_equal(tsf["B"][keep].to_numpy(), tp.deVsFirst["B"].to_numpy().astype(int))
    gB = gsf["B"]
    assert sorted(gsf["GeneID"][gB.notna() & (gB != "Null")]) == sorted(tp.design["GeneID"])
    assert len(dsf) == len(tp.design) and (dsf["case"].to_numpy() == tp.design["case"].to_numpy()).all()
    tf = S["tpm_file"]
    assert allEqual(tf[count_cols][keep].to_numpy(), tp.tpm.to_numpy()) and (tf[count_cols][~keep] == 0).all().all()
    assert len(S["r1_line2"]) == 150
    assert grepl("made by simTPM", S["err_tp"]) and grepl("absent from the FASTA", S["err_fa"])
    assert list(S["cl"].iloc[:, 3:].sum(axis=0)) == [1000, 3000]


def test_simFASTQ_keeps_extra_simBulk_outputs_passed_through(fq1):
    S = fq1
    files, tp, tg, dest = S["files"], S["tp"], S["tg"], S["dest"]
    assert list(files) == list(simulate._outputPaths(dest))
    assert list(tg.columns) == ["sample", "R1", "R2", "adapter.dimers"] and list(tg["sample"]) == list(tp.tpm.columns)
    assert all(os.path.exists(os.path.join(dest, f)) for f in tg["R1"])
    assert list(tg["R1"]) == [s + "_R1.fastq.gz" for s in tg["sample"]] and list(tg["R2"]) == [s + "_R2.fastq.gz" for s in tg["sample"]]
    fx = S["fx"]
    assert all(k in fx for k in ("effectivelength", "noptical", "nmolecules", "nobserved")) and S["fx_exist"]
    nm, no = S["nm"], S["no"]
    count_cols = [c for c in S["counts"].columns if c not in ("TranscriptID", "Length", "GeneID")]
    assert list(nm.columns) == list(S["counts"].columns) and (no[count_cols] <= nm[count_cols]).all().all()
    tgx = S["tgx"]
    assert all(c in tgx.columns for c in ("I1", "adapter.dimers", "library.complexity"))
    assert all(os.path.exists(os.path.join(S["dx"], f)) for f in tgx["I1"]) and (tgx["library.complexity"] > 0).all()


def test_simFASTQ_passes_a_background_file_to_simBulk_and_saves_the_background_reads(fq1, bg):
    S = fq1
    assert S["fb_bg_exists"]
    bt, cb = S["bt"], S["cb"]
    assert list(bt.columns) == ["ID", "source", "Length", "A_rep1", "B_rep1"] and list(bt["ID"]) == bg["sq_names"]
    assert list(bt.iloc[:, 3:5].sum(axis=0) + cb.iloc[:, 3:5].sum(axis=0)) == [3000, 4000]
    assert (bt["B_rep1"][bt["source"] == "intronic"] > 0).all() and not S["dest_bg_exists"]


def test_1_vs_2_threads_give_identical_counts(fq1):
    assert fq1["rc1"].equals(fq1["rc2"])


def test_simFASTQ_simulates_every_call_also_into_a_folder_that_holds_a_finished_run(fq1):
    assert any(grepl("Simulating reads", m) for m in fq1["msg_again"]) and fq1["r1m_lines"] > 1


def test_simFASTQ_a_failed_run_leaves_the_earlier_run_as_it_was_a_new_run_replaces_it_whole(fq1):
    assert fq1["whole_err"] != "" and fq1["whole_same"] and not fq1["whole_stage"]
    assert grepl("it is a directory", fq1["whole_dir_err"]) and fq1["whole_same2"] and not fq1["whole_stage2"]
    fn, left, tg = fq1["whole_fn"], fq1["whole_left"], fq1["whole_targets"]
    assert all(os.path.exists(f) for f in fn.values()) and all(f.startswith(fq1["whole_dir"]) for f in fn.values())
    assert not any(re.search(r"_I1\.fastq\.gz$|^nmolecules|^nobserved|^noptical", f) for f in left) and "notes.txt" in left
    assert set(left) == set([os.path.basename(f) for f in fn.values()] + list(tg["R1"]) + list(tg["R2"]) + ["notes.txt"])
    assert fq1["whole_counts"].iloc[:, 3].sum() == 900



@pytest.fixture(scope="module")
def fq2(tmpd, fq1):
    S = {}
    fa = tempfile(tmpd, fileext=".fa")
    ids = make_synth_fasta(fa, n_multi=15, n_single=10)
    ctg = _readFasta(fa)
    keep = ctg["TranscriptID"].isin(ids[0:50]).to_numpy()
    blf = pd.DataFrame({"TranscriptID": ctg["TranscriptID"][keep], "GeneID": ctg["GeneID"][keep], "Baseline": runif(int(keep.sum())), "EffectiveLength": 400.0}).reset_index(drop=True)
    dq = tempfile(tmpd, "sirat-quote-")
    set_seed(11)
    tq = simTPM(blf, group=['A"x', 'A"x', "B", "B"], de={}, library_size=1000)
    S["tq"] = tq
    S["f1"] = f1 = msgs(lambda: simFASTQ(tq, transcript_file=fa, output_dir=dq, optical_duplication_rate=0.05))
    tg = pd.read_csv(f1["value"]["targets"], sep="\t", quoting=3, dtype=str, keep_default_na=False)
    S["tg_ok"] = list(tg["sample"]) == list(tq.tpm.columns) and all(os.path.exists(os.path.join(dq, f)) for f in list(tg["R1"]) + list(tg["R2"]))
    set_seed(12)
    tq2 = simTPM(blf, group=['A"x', 'A"x', "B", "B"], de={}, library_size=1500)
    S["f3"] = f3 = msgs(lambda: simFASTQ(tq2, transcript_file=fa, output_dir=dq))
    S["f3_counts"] = pd.read_csv(f3["value"]["counts"], sep="\t", quoting=3, keep_default_na=False, na_values=["NA"])[list(tq2.tpm.columns)].sum(axis=0)
    set_seed(13)
    ts = simTPM(blf, group=["trt/1", "trt/1", "B", "B"], de={}, library_size=500)
    ds = tempfile(tmpd, "sirat-slash-")
    S["err_slash"] = errmsg(lambda: simFASTQ(ts, transcript_file=fa, output_dir=ds))
    S["ds_exists"] = os.path.isdir(ds)
    dc = tempfile(tmpd, "sirat-dots-")
    S["err_ls"] = errmsg(lambda: simFASTQ(tq, transcript_file=fa, output_dir=dc, library_size=10))
    S["dc_exists"] = os.path.isdir(dc)
    S["err_two"] = errmsg(lambda: simFASTQ(tq, transcript_file=fa, output_dir=dc, simplify_transcript_names=False, expression_levels=1))
    di = tempfile(tmpd, "sirat-i1-")
    set_seed(14)
    f5 = msgs(lambda: simFASTQ(tq, transcript_file=fa, output_dir=di, umi_length=8))
    S["f5_cols"] = list(read_delim(f5["value"]["targets"]).columns)
    S["f6"] = f6 = msgs(lambda: simFASTQ(tq, transcript_file=fa, output_dir=di))
    S["f6_cols"] = list(read_delim(f6["value"]["targets"]).columns)
    return S


def has(m, pattern):
    return any(grepl(pattern, x) for x in m["msg"])


def test_simFASTQ_with_quotes_in_sample_names_unsafe_sample_names_are_refused(fq2):
    f1, f3 = fq2["f1"], fq2["f3"]
    assert "noptical" in f1["value"] and fq2["tg_ok"]
    assert has(f3, "Simulating reads") and (fq2["f3_counts"] == 1500).all()
    assert grepl("sample names become file names", fq2["err_slash"]) and not fq2["ds_exists"]


def test_simFASTQ_refuses_the_simBulk_arguments_it_sets_itself(fq2):
    assert grepl("sets library.size itself", fq2["err_ls"]) and not fq2["dc_exists"]
    err = fq2["err_two"]
    assert grepl("expression.levels", err) and grepl("simplify.transcript.names", err) and grepl("itself", err)


def test_simFASTQ_lists_I1_only_when_the_run_writes_it(fq2):
    assert "I1" in fq2["f5_cols"]
    assert has(fq2["f6"], "Simulating reads") and "I1" not in fq2["f6_cols"]
