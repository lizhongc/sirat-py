"""Golden cases, Python side: the twin of each case in cases.R, under the same name.

CASES[name] is a function of no arguments, or (function, options) with options
  rtol: relative tolerance for doubles (default 0: exact).
test_golden.py calls set_seed(seed) from the expected file first, then the function, and compares
its value, warnings and error with R's. Cases named replay_* are run by test_replay.py instead.
"""

import math

import numpy as np

from sirat import _core
from sirat import _rbase as rb
from sirat._roptim import optim, uniroot
from sirat._rstats import (dgamma, digamma, dnorm, dpois, lgamma, plogis, pnorm, psigamma,
                           qnorm, rbinom, rchisq, rexp, rgamma, rnorm, rpois, runif, sample,
                           set_seed, trigamma)

from golden import DATA

CASES = {}


def case(fn):
    CASES[fn.__name__] = fn
    return fn



@case
def rng_runif():
    return [runif(1000), runif(5, -0.0025, 0.0025), runif(3, 2, 2), runif(4, [0, 10], [1, 20])]


@case
def rng_rnorm():
    return [rnorm(2000), rnorm(6, [0, 10, -5], [1, 2]), rnorm(3, 1, 0)]


@case
def rng_rgamma():
    shapes = [0.05, 0.5, 0.99, 1, 1.5, 3, 30, 1e4]
    return [rgamma(4000, shapes), rgamma(10, shape=2, scale=[0.1, 10]), rgamma(5, shape=0.3, rate=4), rgamma(3, shape=0)]


@case
def rng_rpois():
    return [rpois(4000, [0, 0.5, 5, 9.9, 10, 10.1, 50, 1e4, 1e7]), rpois(3, 3e9)]


@case
def rng_rbinom():
    return [rbinom(4000, [1, 5, 20, 100, 1e4, 1e6], [0.01, 0.3, 0.5, 0.7, 0.99]), rbinom(4, [0, 10], [0, 1]), rbinom(3, 3e9, 0.2)]


@case
def rng_rchisq():
    return rchisq(2000, [0.5, 1, 5, 100])


@case
def rng_rexp():
    return [rexp(2000), rexp(6, [0.5, 2, 1000])]


@case
def rng_sample():
    return [sample(10), sample(20, 6), sample(1e6, 5), sample(["A", "C", "G", "T"], 50, True),
            sample([-2.0, 2.0], 30, replace=True), sample(7, 1), sample(100, 100, replace=True),
            sample([3.5, 1.5, 8.0], 2), sample(65537, 4), sample(2 ** 31 + 5, 3, replace=True)]


@case
def rng_stream():
    a = runif(3)
    b = rnorm(3)
    g = rgamma(3, 2)
    p = rpois(3, 4)
    s = sample(5)
    u = runif(2)
    return [a, b, g, p, s, u]


@case
def rng_seeds():
    r = []
    for k in (0, 1, -1, 123456789, -2147483647, 2147483647):
        set_seed(k)
        r.append(runif(3))
    return r


@case
def rng_na():
    return [rnorm(3, 0, -1), rpois(2, -1), rbinom(2, 5, 2)]


@case
def rng_long():
    x = rnorm(100000)
    return [int(np.sum(x > 0)), x[[0, 49999, 99999]], runif(1)]



GRID = np.array([-math.inf, -50, -3, -1, -0.5, 0, 1e-300, 1e-10, 0.25, 0.5, 1, 2.5, 7, 40, 1e3, math.inf, math.nan, math.nan])


@case
def math_dnorm():
    return [dnorm(GRID), dnorm(GRID, 1, 2), dnorm(GRID, log=True), dnorm([0, 1], [0, 1, 2], [1, 0.5])]


@case
def math_pnorm():
    return [pnorm(GRID), pnorm(GRID, 1, 3), pnorm(GRID, lower_tail=False), pnorm(GRID, log_p=True), pnorm(GRID, lower_tail=False, log_p=True)]


@case
def math_qnorm():
    p = np.array([0, 1e-300, 1e-20, 0.001, 0.025, 0.3, 0.5, 0.7, 0.975, 0.999, 1, 1.5, -0.1, math.nan])
    return [qnorm(p), qnorm(p, 2, 3), qnorm(p, lower_tail=False), qnorm(rb.log([1e-5, 0.5, 0.9]), log_p=True)]


@case
def math_plogis():
    return [plogis(GRID), plogis(GRID, 2, 0.5), plogis(GRID, lower_tail=False), plogis(GRID, log_p=True)]


@case
def math_dgamma():
    x = np.array([0, 1e-8, 0.1, 0.5, 1, 2, 10, 100, math.inf, -1])
    return [dgamma(x, 2.5, 0.7), dgamma(x, 0.5, scale=3), dgamma(x, 1), dgamma(x, 30, 2, log=True), dgamma(x, 0), dgamma(1, -1)]


@case
def math_dpois():
    return [dpois(np.arange(21), 4), dpois([0, 1, 2.5, 1e6], [0, 1e6]), dpois(np.arange(6), 2, log=True)]


@case
def math_gamma():
    x = np.array([-2.5, -1, 0, 1e-10, 0.3, 1, 2, 7.5, 50, 1e5, math.inf, math.nan])
    return [digamma(x), trigamma(x), lgamma(x), psigamma(x, 2), psigamma([0.5, 3, 20], [0, 1, 2, 3])]



@case
def base_math1():
    x = np.concatenate([np.linspace(-700, 700, 20001), [-1, 0, 1e-320, math.nan, math.nan, math.inf, -math.inf, 1e-9, -1.4e-8, 1.5e-8, 2e-16, -2.3e-16, 3e-16]])
    p = np.concatenate([rb.exp(np.linspace(-700, 700, 20001)), [0, -1, math.nan, math.inf]])
    return [rb.exp(x), rb.log(p), rb.log1p(np.concatenate([p, [-0.5, -1, -2], x])), rb.expm1(x), rb.log2(p), rb.log10(p), rb.log(p, 3), rb.log(p, 10),
            rb.sqrt(np.concatenate([np.arange(131.0), [-0.0, 1e-300, 0.5, 2, -1, math.nan, math.inf]]))]


@case
def base_pow():
    x = np.concatenate([np.linspace(-12, 12, 4801), 0.1 * np.arange(1, 201), [1e10, -1e-10, 0, -0.0, 1, math.nan, math.nan, math.inf, -math.inf]])
    y = np.array([-3, -1.5, -1, 0, 0.5, 1, 2, 3, 4, 7.25, math.inf, -math.inf, math.nan])
    xs = x[[0, 2399, 2400, 4800, 4899, 5004, 5005, 5006, 5008, 5009]]
    outer = np.array([[rb.rpow(a, b) for b in y] for a in xs])
    return [rb.rpow(x, 2), rb.rpow(x, 3), rb.rpow(x, 4), rb.rpow(x, 0.5), rb.rpow(x, -1.5), rb.rpow(x, 7),
            rb.rpow(np.abs(x), 1.37), outer, rb.rpow(2, np.arange(1, 11)), rb.rpow(np.arange(1, 6), 2)]


@case
def base_sums():
    x = rnorm(100000) * 1e3 + 1e6
    m = (rexp(15000) * rb.rpow(10, rnorm(15000, 0, 3))).reshape(300, 50, order="F")
    flat = m.reshape(-1, order="F").copy()
    flat[sample(15000, 40) - 1] = math.nan
    mna = flat.reshape(300, 50, order="F")
    return [rb.sum(x), rb.mean(x), rb.cumsum(x)[[0, 998, 99999]], rb.sum(np.append(x[:10], math.nan)),
            rb.sum(np.append(x[:10], math.nan), na_rm=True),
            rb.sum(np.arange(1, 100001, dtype=float)),
            rb.mean(np.arange(1, 8, dtype=np.int32)), rb.mean([1e308, 1e308, -1e308]),
            rb.colSums(m), rb.rowSums(m), rb.colMeans(m), rb.rowMeans(m), rb.colSums(mna),
            rb.colSums(mna, na_rm=True), rb.rowSums(mna, na_rm=True), rb.colMeans(mna, na_rm=True),
            rb.rowMeans(mna, na_rm=True), rb.rowMeans(mna)]



def fr(p, a):
    return rb.rpow(a - p[0], 2) + 100 * rb.rpow(p[1] - rb.rpow(p[0], 2), 2)


@case
def optim_nm():
    o1 = optim([-1.2, 1], fr, a=1)
    o2 = optim([rb.log(200), rb.log(50)], lambda p: rb.sum(rb.rpow(rb.exp(p) - np.array([180, 60]), 2)), control={"reltol": 1e-14, "maxit": 5000})
    o3 = optim([1, 2, 3], lambda p: rb.sum(rb.rpow(p - np.array([0.5, -1, 4]), 2)) + p[0] * p[1], control={"maxit": 20})
    o4 = optim([-1.2, 1], fr, a=2, control={"parscale": [2, 0.5], "fnscale": 3})
    return [o1, o2, o3, o4]


@case
def optim_bfgs():
    o1 = optim([-1.2, 1], fr, a=1, method="BFGS", control={"maxit": 1000})
    o2 = optim([-1.2, 1], fr, a=1, method="BFGS")
    o3 = optim([0.3, -2, 5], lambda p: rb.sum(rb.rpow(p - np.arange(1, 4), 2) * np.array([1, 10, 100])) + rb.exp(p[0]), method="BFGS", control={"ndeps": [1e-4, 1e-3, 1e-2], "parscale": [1, 2, 3]})
    return [o1, o2, o3]


@case
def optim_1d_warning():
    return optim([3], lambda p: rb.rpow(p - 1, 2))


@case
def uniroot_():
    u1 = uniroot(lambda x: math.cos(x) - x, [0, 2], tol=1e-12)
    u2 = uniroot(lambda x, k: rb.rpow(x, 3) - k, [-40, 40], k=7, tol=1e-12)
    u3 = uniroot(lambda x: rb.exp(x) - 5, [0, 10])
    u4 = uniroot(lambda x: x - 1, [1, 3])
    return [{k: u[k] for k in ("root", "f_root", "iter", "estim_prec")} for u in (u1, u2, u3, u4)]


CASES["uniroot"] = CASES.pop("uniroot_")


@case
def uniroot_error():
    return uniroot(lambda x: rb.rpow(x, 2) + 1, [-1, 1])



TOY = str(DATA / "toy.fa")


@case
def core_scanFasta():
    return [_core.C_scanFasta(TOY, False), _core.C_scanFasta(TOY, True)]


@case
def core_fastaHeaders():
    return _core.C_fastaHeaders(str(DATA / "toy-bg.fa"))


@case
def core_scanFasta_missing():
    return _core.C_scanFasta("tests/golden/data/no-such-file.fa", False)


@case
def core_bandSum():
    return _core.C_bandSum(np.linspace(0.1, 5, 50), [0, 10, 30], [5, 12, 20], np.arange(1, 38) / 37)


@case
def core_pcrCopies():
    return [_core.C_pcrCopies(10, 0.9, 20, 3, [20261006, 1], 2000), _core.C_pcrCopies(12, 0.8, 0, 0, [5, 7], 50)]



import pandas as pd
import scipy.sparse as sps

from sirat import abundanceModels as AM
from sirat import baselineGene as BG
from sirat import engine as EN
from sirat import pcr as PCR
from sirat import utils as UT
from sirat import variation as VA
from sirat.params import simParams
from sirat.simAbundance import simAbundance
from sirat.simCounts import simCounts, simFrac
from sirat.simPairCounts import simPairCounts


@case
def utils_checks():
    return [UT._checkNumber(3, "x", 1, 10, True), UT._checkNumber(2.5, "x", 0, 1e9), UT._pcrBeta(0.8, 0.1, "sd"), UT._pcrBeta(0.8, 0, "sd"),
            UT._nonzero(np.array([[0, 0, 0], [2, 3, 4]]), "m"), UT._nonzero(sps.csc_matrix(([5, 6, 7], ([1, 0, 2], [0, 2, 2])), shape=(3, 3)), "m")]


@case
def utils_checkNumber_error():
    return UT._checkNumber(2.5, "n.proposals", 1, 1e9, True)


@case
def utils_pcrBeta_error():
    return UT._pcrBeta(0.8, 0.5, "pcr.efficiency.sd")


@case
def params_default():
    return simParams()


@case
def params_custom():
    return simParams(dist="PT", trend="inv-sq", mean=[-3, -2], var=0.3, skewness=1, k=4, noisy=[1, 3], unit="gene", duplication_rate=[0.2, None], pcr_cycles=[10, 12], pcr_efficiency=0.9)


@case
def params_error_arg():
    return simParams(dist="x")


@case
def params_error_dup():
    return simParams(duplication_rate=1.5)


@case
def engine_internals():
    p = simParams(var=0.2)
    m = np.array([[0.5, 30], [2, 400]])
    return [EN._trigammaInverse(0.2), EN._trigammaInverse(1e-8), EN._trigammaInverse(1e8), EN._invchisqSkewness(0.3),
            EN._delta(p, 50), EN._delta(simParams(dist="lognormal", var=0.5), 20), EN._delta(simParams(dist="PTIII", var=0.5), 20),
            EN._delta(simParams(dist="PTIII", var=0.5, skewness=-2), 20), EN._delta(simParams(dist="PTIII", var=0.5, skewness=0), 20), EN._delta(simParams(var=0), 3),
            EN._trendFactor(m, "inverse"), EN._trendFactor(m, "inv-sq"), EN._trendFactor(m, "null"),
            EN._groupExpand({"b": 2, "a": 1}, ["a", "b", "a"], 3, "mean"), EN._groupExpand(5, None, 4, "mean"),
            EN._pcrSamples(simParams(duplication_rate=[0.3, None], pcr_cycles=[8, 12]), ["x", "y", "x"], 3)]


@case
def engine_groupExpand_error():
    return EN._groupExpand([1, 2], ["a", "b", "c"], 3, "mean")


@case
def pcr_functions():
    return [PCR.pcrAmplify([0, 5, 1e7, 3e7, 100], 0.8, [3, 12, 12, 2, 0]), PCR.pcrAmplify([2, 3], [0.5, 0.9], 4), PCR.pcrMoments(0.8, 12), PCR.pcrMoments([0.5, 0.9], [0, 10]),
            PCR._duplicationRate(0.3, 0.8, 12), PCR._rhoForDuplication(0.3, 0.8, 12), PCR._rhoForDuplication(0.01, 0.5, 6)]


@case
def variation_functions():
    M = np.array([10, 0, 5, 85, 20, 30, 10, 40], dtype=float).reshape(4, 2, order="F")
    p = simParams(trend="inverse", unit="gene", var=0.3, noisy=2, k=3)
    phi = VA._dispersion(M, [1000, 500, 2000, 800], [1e6, 2e6], ["a", "b"], ["g1", "g1", "g2", "g3"], p)
    return [VA._perMillion(M), phi, VA._drawTPM(M, phi), VA._dispersion(M, None, 1e6, ["u", "u"], None, simParams(var=0.1))]


@case
def baseline_gene():
    cnt = np.array([0, 1, 1, 2, 3, 0, 7, 12, 1, 1, 2, 40, 0, 0, 5, 1, 1, 3, 9, 2, 2, 4, 1, 100], dtype=float).reshape(12, 2, order="F")
    return [BG._goodTuringProportions(cnt), BG.baselineQuantiles(cnt, ngrid=101), BG._baselineProps(None, "basal")[[0, 1, 99, 34543]], BG._baselineProps(500, "kidney"),
            BG._baselineProps(None, [1, 3, 0, 6]), BG._baselineProps(1000, "H1")]


@case
def abundance_models():
    x = np.concatenate([rpois(300, 3), rpois(100, 40), np.zeros(80), rpois(20, 2000)])
    f1 = AM._abFit("LN2", x)
    f2 = AM._abFit("Zipf", x)
    return [f1, f2, AM._abPost(f1, x), AM._abShift(f1), AM._abShift(f2), AM._abDraw(f1, 50), AM._abDraw(f2, 20), AM._abNLL([0.1, -3, 0.5, 6, 0.4], "LN2", np.array([0, 1, 2, 1500.0]), np.array([3, 2, 1, 1.0]))]


@case
def simAbundance_basic():
    return simAbundance(["b", "a", "b", "c", "a"], ngenes=300)


@case
def simAbundance_batch():
    return simAbundance(pd.Categorical(["x", "y", "x", "y"], categories=["y", "x"]), baseline="soleus", de=dict(prop=0.2, lfc=1.5, dist="uniform"), batch=[1, 1, 2, 2], be=dict(prop=0.3, lfc=0.5, dist="normal"), effects="reference")


@case
def simAbundance_named():
    return simAbundance(["a", "b", "c", "c"], ngenes=200, baseline=runif(200), de=dict(prop={"c": 0.3, "b": 0.1}, lfc={"b": 1, "c": 2}))


@case
def simAbundance_error():
    return simAbundance(["a", "b"], ngenes=100, de=dict(prop=[0.1, 0.2]))


@case
def simCounts_default():
    return simCounts(simAbundance(["a", "a", "b", "b"], ngenes=400), library_size=1e5)


@case
def simCounts_pcr():
    ab = simAbundance(["a", "a", "b", "b", "b"], ngenes=300, batch=[1, 2, 1, 2, 1])
    return simCounts(ab, simParams(dist="PTIII", trend="inverse", mean=[-3, -2.5], noisy=4, k=5, duplication_rate=[0.4, None], pcr_cycles=[12, 8]), library_size=[2e5, 1e5, 3e5, 2e5, 1e5])


@case
def simCounts_matrix():
    a = runif(600).reshape(200, 3, order="F")
    a = a / rb.colSums(a)
    return [simCounts(a, simParams(dist="lognormal", trend="inv-sq", var=0.2), library_size=5e4), simCounts(a, simParams(unit="gene"), library_size=1e8, group=["u", "v", "u"], composition="rescale")]


@case
def simCounts_error():
    return simCounts(np.full((2, 2), 0.5), composition="fixnull")


@case
def simFrac_basic():
    return simFrac(simAbundance(["a", "b", "b"], ngenes=150), simParams(duplication_rate=0.2), library_size=2e4, size=5)


@case
def simPairCounts_basic():
    return simPairCounts(simAbundance(["a", "a", "b", "b"], ngenes=250), ratio=dict(prop=0.2, lfc=1.2, dist="normal"), sigma={"a": 0.2, "b": 0.4}, tau=0.5, library_size=1e5)



import copy
import gzip
import os
import shutil
import tempfile

import pytest

from sirat import gencode as GC
from sirat._rbase import sortStrings
from sirat._rds import readRDS
from sirat.baselineTx import makeBaseline
from sirat.design import caseNames, makeDesign, registerCase
from sirat.simulate import simTPM

QD = "tests/golden/data/quant"
QP = "tests/golden/data/quant-plain"
QB = "tests/golden/data/quant-big"
TXFA = "tests/golden/data/tx.fa"
BUILTIN = os.environ.get("SIRAT_BASELINES", "../SIRAT-release/data-raw/baselines")


def builtin_rds():
    f = os.path.join(BUILTIN, "GSE227748-Basal-gencodeM38.rds")
    if not os.path.exists(f):
        pytest.skip("set SIRAT_BASELINES to the folder of GSE227748-Basal-gencodeM38.rds")
    return f


TDES = dict(DTE=dict(prop=0.3), DTU=dict(prop=0.2), DTUswap=dict(prop=0.2, lfc=2), DTEDTU=dict(prop=0.2, lfc=1.5, dist="normal"))


def gtf_cache():
    cache = tempfile.mkdtemp(prefix="cache")
    shutil.copy("tests/golden/data/toy.gtf.gz", os.path.join(cache, "gencode.vT1.annotation.gtf.gz"))
    return cache


@case
def gencode_fields():
    return [GC._headerField(["a|b|c", "x", None], 2), GC._readFasta(TXFA), GC._parseGTFtable("tests/golden/data/toy.gtf.gz"), GC._gencodeURL("mm39", "M39")]


@case
def rds_read():
    x = readRDS(builtin_rds())
    return [x.source, x.TranscriptID[[0, 1, 2, 3, 4, 99999]], x.GeneID[:3], x.TranscriptType[:3], x.NumReads[[0, 1, 2, 99999], :], x.EffectiveLength[[0, 1, 2, 3, 4, 104554]], len(x.TranscriptID)]


@case
def baselineTx_observed():
    return makeBaseline(QD, dist="observed")


@case
def baselineTx_GT():
    return makeBaseline(QD, dist="GT")


@case
def baselineTx_EB():
    return makeBaseline(QD, dist="EB")


@case
def baselineTx_LN2():
    return makeBaseline(QD, dist="LN2")


@case
def baselineTx_Zipf():
    return makeBaseline(QD + "/s1/quant.sf", dist="Zipf", set="protein_coding")


@case
def baselineTx_tx2gene():
    return makeBaseline(QP, dist="observed", tx2gene=pd.read_csv("tests/golden/data/tx2gene.tsv", sep="\t"))


@case
def baselineTx_fasta():
    return makeBaseline(QP, dist="observed", set="protein_coding", fasta=TXFA)


@case
def baselineTx_canonical():
    return makeBaseline(QP, dist="observed", set="canonical", assembly="hg38", release="T1", cache=gtf_cache())


@case
def baselineTx_MANE():
    return makeBaseline(QD, dist="GT", set="MANE", assembly="hg38", release="T1", cache=gtf_cache())


@case
def baselineTx_nogene_error():
    return makeBaseline(QP, dist="observed")


@case
def baselineTx_set_error():
    return makeBaseline(QD, set="canonical")


@case
def baselineTx_builtin():
    cache = tempfile.mkdtemp(prefix="cache")
    shutil.copy(builtin_rds(), cache)
    b = makeBaseline(dist="observed", assembly="mm39", release="M38", cache=cache)
    sub = b.iloc[np.arange(0, len(b), 997)]
    sub.index = [str(i + 1) for i in sub.index]
    return [len(b), sub, rb.sum(b["Baseline"].to_numpy()), rb.sum(b["EffectiveLength"].to_numpy())]


@case
def baselineTx_EB_big():
    return makeBaseline(QB, dist="EB")


@case
def baselineTx_LN2_big():
    return makeBaseline(QB, dist="LN2", set="protein_coding")


@case
def baselineTx_Zipf_big():
    return makeBaseline(QB + "/s2", dist="Zipf")


@case
def design_make():
    return [makeDesign(makeBaseline(QD, dist="observed"), ["a", "a", "b", "b", "c"], de=TDES), caseNames()]


@case
def design_default():
    return makeDesign(makeBaseline(QD, dist="observed"), ["y", "x"])


@case
def design_register():
    registerCase("MyUp", eligible=lambda B: rb.sum(B) > 0, effect=lambda B, lfc, a: B * 3)
    return [caseNames(), makeDesign(makeBaseline(QD, dist="observed"), ["a", "b"], de=dict(MyUp=dict(prop=0.25, dist="uniform")))]


@case
def design_error_n():
    return makeDesign(makeBaseline(QD, dist="observed"), ["a", "b"], de=dict(DTU=dict(prop=1), DTEDTU=dict(prop=1)))


@case
def simTPM_basic():
    s = simTPM(makeBaseline(QD, dist="observed"), ["a", "a", "b", "b", "c", "c"], de=TDES, params=simParams(var=0.2, trend="inverse"), library_size=1e6)
    return [s, repr(s).split("\n")]


@case
def simTPM_design():
    b = makeBaseline(QD, dist="observed")
    d = makeDesign(b, ["a", "b"], de=TDES)
    return simTPM(b, ["a", "b", "a", "b"], de=d, params=dict(dist="lognormal", unit="gene"))


@case
def simTPM_noefflen():
    b = makeBaseline(QD, dist="GT")[["TranscriptID", "GeneID", "Baseline"]]
    return simTPM(b, ["u", "v", "v"], de=dict(DTE=dict(prop=0.5)), params=simParams(dist="PTIII", noisy=2, k=3), library_size=[1e6, 2e6, 3e6])


@case
def simTPM_error():
    return simTPM(makeBaseline(QD, dist="observed"), ["a", "b"], params=simParams(duplication_rate=0.2))



from golden import dir_md5, file_md5, output_md5, output_prefix
from sirat import adapters as AD
from sirat import background as BGR
import importlib
BS = importlib.import_module("sirat.backgroundSequences")
from sirat import fraglen as FL
from sirat import qualityProfile as QPR
from sirat.backgroundSequences import backgroundSequences
from sirat.qualityProfile import estimateQualityProfile, getQualityProfile
from sirat.scanFasta import scanFasta
from sirat.simBulk import simBulk
from sirat.simulate import simFASTQ

TOYBG = "tests/golden/data/toy-bg.fa"
TOYGENOME = str(DATA / "toy-genome.fa")


@case
def fraglen_helpers():
    return [FL._fragWeights("gamma", 250, 85, 20, 1000), FL._fragWeights("lognormal", 180, 70, 20, 500), FL._truncMoments("lognormal", 180, 70, 20, 500), FL._realisedParams("lognormal", 180, 70, 20, 500), FL._realisedParams("gamma", 300, 105, 50, 1000), FL._complexityForDuplication(0.3, 3000, 12, 0.8, 0, 0), FL._complexityForDuplication(0.05, 100000, 10, 0.9, 20, 3)]


@case
def fraglen_error():
    return FL._realisedParams("lognormal", 100, 400, 20, 500)


@case
def fraglen_dup_error():
    return FL._complexityForDuplication(0.99, 3000, 12, 0.8, 0, 0)


@case
def adapters_readThrough():
    return [AD._readThrough("nextera"), AD._readThrough("truseq", "acgt+ttga"), AD._readThrough("truseq", "ACGT"), AD._readThrough("nextera", "1"), AD._readThrough(dict(r1="AAA{i7}CC", r2="gg{i5}T"), "AC+GT"), AD._readThrough(dict(r1="AAA{i7}CC", r2="GG"))]


@case
def adapters_error():
    return AD._readThrough(dict(r1="AXA", r2="G"))


@case
def quality_builtin():
    return [[repr(getQualityProfile(n)).split("\n") for n in QPR._profiles()], QPR._profileForC(getQualityProfile("novaseq6000-100"))]


@case
def quality_error():
    return getQualityProfile("nope")


@case
def quality_counts():
    cn = QPR._qualityCounts(["II#9-I", "#-II", "9999I-", "I-"], ["I9", "--#I", "IIII#", "9#"], probs=[0.3, 0.6])
    return [cn, QPR._profileFromCounts(cn, "x", "y")]


@case
def quality_estimate():
    p = output_prefix("q")
    simBulk(TOY, [1, 2, 3, 4], p, library_size=600, quality_profile="nextseq500-81", nthreads=1)
    e = estimateQualityProfile(p + "_R1.fastq.gz", p + "_R2.fastq.gz", n=250, name="est")
    return [e, repr(e).split("\n"), QPR._getQualityProfile(e).name]


@case
def background_read():
    return BGR._readBackground(TOYBG, TOY, [5, 2, 1, 1])


def _bulk(r):
    return [r, r.attrs.get("adapter.dimers"), r.attrs.get("library.complexity")]


@case
def simBulk_options():
    p = output_prefix("b")
    tx = list(scanFasta(TOY)["TranscriptID"])[::-1]
    r = simBulk(TOY, pd.Series([2, 0, 5, 1], index=tx), p, library_size=1500, quality_profile="novaseq6000-100", strandedness=-1, fragment_length="medium", fragment_length_family="gamma", degradation_rate=0.5, gc_bias="mild", optical_duplication_rate=0.02, adapter_dimer_rate=0.01, adapter="nextera", read_names="illumina", illumina_header=dict(index="ACGT+TTGA", lanes=2, run=7), umi_length=6, umi_location="R2", umi_spacer="T", nthreads=2)
    return _bulk(r) + [output_md5(p)]


@case
def simBulk_global():
    p = output_prefix("b")
    r = simBulk(TOY, [3, 1, 0.5, 2], p, library_size=2000, simulate_sequencing_error=False, duplication_rate=0.2, umi_length=8, read_order="global", background=TOYBG, gc_bias=list(np.r_[np.arange(1, 11), np.arange(10, -1, -1)] + 0.5), simplify_transcript_names=True, nthreads=4)
    return _bulk(r) + [r.attrs["background"], output_md5(p)]


@case
def simBulk_errors():
    def e(**kw):
        ev = kw.pop("expression_levels", [1, 2, 3, 4])
        try:
            simBulk(TOY, ev, output_prefix("e"), **kw)
            return "ok"
        except ValueError as err:
            return str(err)
    return [e(gc_bias="x"), e(gc_bias=[1, 2, 3]), e(duplication_rate=0.999), e(umi_spacer="AC"), e(quality_profile="novaseq-10x"), e(illumina_header=dict(foo=1), read_names="illumina"), e(illumina_header=dict(index="A-B"), read_names="illumina"), e(degradation_rate=100, fragment_length_min=10000, fragment_length_max=20000, fragment_length_mean=15000, fragment_length_sd=2000), e(fragment_length_sd=0), e(adapter="x"), e(expression_levels=pd.Series([1, 2, 3, 4], index=["a", "b", "c", "d"]))]


_FQ = dict(quality_profile="nextseq500-81", nthreads=2, optical_duplication_rate=0.01, duplication_rate=0.2, umi_length=6, degradation_rate=0.2)


@case
def simFASTQ_basic():
    b = makeBaseline(QD, dist="observed")
    s = simTPM(b, ["a", "a", "b"], de=TDES, library_size=[800, 1000, 1200])
    d = os.path.join(tempfile.mkdtemp(), "fq")
    f = simFASTQ(s, TXFA, d, **_FQ)
    f2 = simFASTQ(s, TXFA, d, **_FQ)
    return [list(f), [os.path.basename(v) for v in f.values()], list(f.items()) == list(f2.items()), dir_md5(d)]


@case
def simFASTQ_background():
    h = [x.split("|") for x in scanFasta(TOY)["TranscriptID"]]
    b = pd.DataFrame({"TranscriptID": [x[0] for x in h], "GeneID": [x[1] for x in h], "Baseline": [1.0, 2, 3, 4]})
    s = simTPM(b, ["x", "y"], de=dict(DTE=dict(prop=0.5)), library_size=1500)
    d = os.path.join(tempfile.mkdtemp(), "fq")
    f = simFASTQ(s, TOY, d, background=TOYBG, read_names="illumina", umi_length=5, umi_location="I1")
    return [list(f), dir_md5(d)]


@case
def simFASTQ_background_error():
    return simFASTQ(simTPM(makeBaseline(QD, dist="observed"), ["x", "y"], library_size=1500), TXFA, os.path.join(tempfile.mkdtemp(), "fq"), background=TOYBG)


@case
def simFASTQ_error():
    return simFASTQ(simTPM(makeBaseline(QD, dist="observed"), ["x", "y"]), TXFA, os.path.join(tempfile.mkdtemp(), "fq"), library_size=5, output_prefix="a")


@case
def backgroundSequences_toy():
    cache = str(DATA / "bg-cache")
    g = BS._gtfGenes(os.path.join(cache, "gencode.vT2.annotation.gtf.gz"))
    o = os.path.join(tempfile.mkdtemp(), "bg.fa.gz")
    backgroundSequences(TOYGENOME, o, release="T2", segments=6, segment_length=1500, cache=cache, intronic=0.04, intergenic=1e-4)
    o2 = os.path.join(tempfile.mkdtemp(), "bg2.fa.gz")
    backgroundSequences(TOYGENOME, o2, release="T2", gene_types=["lncRNA", "protein_coding"], segments=3, segment_length=400, cache=cache)
    with gzip.open(o, "rt") as con:
        lines = [l.rstrip("\n")[:60] for l in con]
    return [g, BS._intergenicSegments(g["genes"], 6, 1500), file_md5(o), lines, file_md5(o2)]


@case
def backgroundSequences_error():
    return backgroundSequences(TOYGENOME, os.path.join(tempfile.mkdtemp(), "x"), intronic=0.5, intergenic=0.6)



from sirat._rstats import rpois as _rpois
from sirat.loadDroplets import loadDroplets
from sirat.moleculesFromCounts import moleculesFromCounts
from sirat.simCells import simCells


def _sparse(df):
    """a sparse DataFrame as R's dgCMatrix and its dimnames"""
    return [sps.csc_matrix(df.sparse.to_coo()), [list(df.index), list(df.columns)]]


@case
def moleculesFromCounts_basic():
    counts = pd.DataFrame(np.array([0, 3, 1, 2, 0, 0, 5, 1, 0.0]).reshape((3, 3), order="F"), index=["c1", "c2", "c3"], columns=["g2", "g1", "g3"])
    t2g = pd.Series(dict(t1="g1", t2="g1", t3="g2", t4="g3", t5="g3", t6="g2"))
    m1 = moleculesFromCounts(counts, t2g)
    m2 = moleculesFromCounts(pd.DataFrame.sparse.from_spmatrix(sps.csc_matrix(counts.to_numpy()), index=counts.index, columns=counts.columns), t2g, canonical=["t2", "t5", "tX", "t6"])
    return _sparse(m1) + _sparse(m2)


@case
def moleculesFromCounts_error():
    return moleculesFromCounts(pd.DataFrame([[1.0, 1.0]], index=["c"], columns=["g1", "gZ"]), dict(t1="g1"))


_i, _j = np.meshgrid(np.arange(1, 31), np.arange(1, 251), indexing="ij")
DROPMOL = pd.DataFrame(((_i * 31 + _j * 17) % 11) // 4, index=["cell%02d" % k for k in range(1, 31)], columns=["tx%03d" % k for k in range(1, 251)])


@case
def loadDroplets_basic():
    labs = pd.Series(["T", "B", "NK"] * 10, index=list(DROPMOL.index)[::-1])
    d = loadDroplets(DROPMOL, cells_loaded=40, droplets=300, ambient_fraction=0.1, barcode_length=6, labels=labs)
    return _sparse(d.molecules) + [d.droplets]


@case
def loadDroplets_barcodes():
    m = DROPMOL.iloc[:, :20]
    d = loadDroplets(pd.DataFrame.sparse.from_spmatrix(sps.csc_matrix(m.to_numpy(dtype=float)), index=m.index, columns=m.columns), cells_loaded=12, droplets=50, ambient_fraction=0, barcodes=["AAAA", "CCCC", "GGGG", "TTTT", "ACGT"], labels=[1, 2, 3] * 10)
    return _sparse(d.molecules) + [d.droplets]


@case
def loadDroplets_error():
    return loadDroplets(DROPMOL, barcodes=["AAAA", "CCC"])


@case
def simCells_10x():
    tx = list(scanFasta(TOY)["TranscriptID"])
    cm = pd.DataFrame(_rpois(20, 3).reshape((5, 4), order="F"), index=["cell%d" % k for k in range(1, 6)], columns=tx)
    d = loadDroplets(cm, droplets=20, ambient_fraction=0.2, barcode_length=16)
    p = output_prefix("cells")
    r = simCells(TOY, d.molecules, p, library_size=1500, quality_profile="novaseq-10x-v2", pcr_efficiency_sd=0.1, optical_duplication_rate=0.03, read_order="global", molecule_table=True, truth_in_read_names=True, nthreads=3)
    return [r, output_md5(p)]


@case
def simCells_dropseq():
    tx = list(scanFasta(TOY, True)["TranscriptID"])
    m = pd.DataFrame(np.array([2, 0, 1, 4, 3, 0, 0, 1.0]).reshape((2, 4), order="F"), index=["ACGTACGTACGT", "TTTTAAAACCCC"], columns=tx)
    p = output_prefix("ds")
    r = simCells(TOY, m, p, library_size=800, quality_profile="nextseq-dropseq", simulate_sequencing_error=False, simplify_transcript_names=True, illumina_header=dict(instrument="NB501", lanes=4))
    return [r, output_md5(p)]


@case
def simCells_errors():
    tx = list(scanFasta(TOY)["TranscriptID"])
    m = pd.DataFrame(np.ones((1, 4)), index=["ACGTACGTACGTACGT"], columns=tx)

    def e(mm=m, **kw):
        try:
            simCells(TOY, mm, output_prefix("e"), library_size=100, **kw)
            return "ok"
        except ValueError as err:
            return str(err)
    b = m.set_axis(["ACGT"], axis=0)
    cz = m.set_axis([tx[0], "zz"] + tx[2:], axis=1)
    return [e(quality_profile="novaseqx-150"), e(illumina_header=dict(index="ACG")), e(pcr_efficiency_sd=0.45), e(pcr_efficiency=0.99), e(b), e(cz), e(m * 0), e(pd.concat([m, m])), e(m.reset_index(drop=True))]



SA = importlib.import_module("sirat.simATAC")
from sirat.simATAC import atacSampler, simATAC

ATACREGIONS = pd.DataFrame({"chr": ["chr2", "chr1", "chr1", "chr2"], "summit": [3000, 9000, 2500, 11000], "id": ["p1", "p2", "p3", "p4"]})


def _sampler():
    return atacSampler(TOYGENOME, ATACREGIONS, baseline=[4, 0, 1, 2.5], tn5_bias="gm12878", window_width=400, n_proposals=40)


@case
def atac_sampler():
    return [dict(_sampler()), SA._atacClassShares(SA._atacPreset("gm12878", "x"))]


@case
def atac_options():
    smp = _sampler()
    p = output_prefix("atac")
    r = simATAC(smp, [3, np.nan, 1, 2], p, library_size=2500, frip=0.4, gc_bias="gm12878", intensity_trend=0.5, optical_duplication_rate=0.02, adapter_dimer_rate=0.01, read_names="illumina", read_order="global", molecule_table=True, pcr_efficiency_sd=0.1, nthreads=3)
    return [r] + [r.attrs[a] for a in ("library.complexity", "background", "chrM", "adapter.dimers", "pi.sig")] + [output_md5(p)]


@case
def atac_noerror():
    smp = atacSampler(TOYGENOME, ATACREGIONS.iloc[:2][["chr", "summit"]], n_proposals=30)
    p = output_prefix("atac")
    r = simATAC(smp, [1, 1], p, library_size=1200, frip=0.2, simulate_sequencing_error=False)
    return [r, r.attrs["background"], r.attrs["pi.sig"], output_md5(p)]


@case
def atac_errors():
    def e(f):
        try:
            f()
            return "ok"
        except ValueError as err:
            return str(err)
    smp = atacSampler(TOYGENOME, ATACREGIONS, n_proposals=20)
    D = pd.DataFrame
    return [e(lambda: atacSampler(TOYGENOME, D({"chr": ["chr1", "chr1"], "summit": [5000, 5100]}))), e(lambda: atacSampler(TOYGENOME, D({"chr": ["chrM"], "summit": [10]}))), e(lambda: atacSampler(TOYGENOME, D({"chr": ["chr1"], "summit": [10], "id": ["a b"]}))), e(lambda: atacSampler(TOYGENOME, ATACREGIONS, window_width=301)), e(lambda: atacSampler(TOYGENOME, ATACREGIONS, fragment_classes="x")), e(lambda: simATAC(smp, [1, 1, 1, 1], output_prefix("e"), frip=0.99)), e(lambda: simATAC(smp, [1, 1, 1, 1], output_prefix("e"), intensity_trend=1)), e(lambda: simATAC(smp, [0, 0, 0, 0], output_prefix("e"))), e(lambda: simATAC(smp, [1, 2, 3], output_prefix("e"))), e(lambda: simATAC(smp, [1, 1, 1, 1], output_prefix("e"), quality_profile="novaseqx-150"))]


def _write_genome(seqs):
    f = output_prefix("genome") + ".fa"
    with open(f, "w") as fh:
        for k, v in seqs.items():
            fh.write(">%s\n%s\n" % (k, v))
    return f


def _err(f):
    try:
        f()
        return "ok"
    except (ValueError, RuntimeError, OSError) as err:
        return str(err)


@case
def review_failed_write():
    p = output_prefix("w")
    with open(p + "_R1.fastq.gz", "w") as fh:
        fh.write("old R1\n")
    os.mkdir(p + "_R2.fastq.gz")
    e = "error" if _err(lambda: simBulk(TOY, [1, 1, 1, 1], p, library_size=100)) != "ok" else "ok"
    q = output_prefix("w")
    simBulk(TOY, [1, 1, 1, 1], q, library_size=100)
    with open(q + "_R1.fastq.gz", "w") as fh:
        fh.write("old R1\n")
    simBulk(TOY, [1, 1, 1, 1], q, library_size=100)
    with open(p + "_R1.fastq.gz") as fh:
        old = fh.read().splitlines()
    return [e, old, sum(f.endswith(".part") for f in os.listdir(os.path.dirname(p))), output_md5(q)]


@case
def review_dimer_umi():
    p = output_prefix("d")
    r = simBulk(TOY, [1, 1, 1, 1], p, library_size=2000, umi_length=8, optical_duplication_rate=0.3, adapter_dimer_rate=0.3, pcr_error_rate=0.01, duplication_rate=0.3, truth_in_read_names=True, nthreads=2)
    return [r, r.attrs.get("adapter.dimers"), output_md5(p)]


@case
def review_barcodes_error():
    m = pd.DataFrame(1, index=["c%d" % k for k in range(1, 301)], columns=["t1", "t2"])
    return loadDroplets(m, droplets=62500, ambient_fraction=0, barcode_length=4)


@case
def review_design():
    b2 = pd.DataFrame({"TranscriptID": ["t1", "t2"], "GeneID": "g", "Baseline": [2.0, 1.0]})
    row = lambda case, lfc, isoform: pd.DataFrame({"GeneID": ["g"], "level": "B", "case": case, "lfc": lfc, "isoform": isoform})
    rf = simTPM(b2, ["A", "B"], de=row("DTE", pd.Categorical(["-2"]), None))
    sw = pd.DataFrame({"GeneID": "g", "level": ["B", "C"], "case": ["DTEDTU", "DTUswap"], "lfc": [2.0, np.nan], "isoform": ["t1", "t1;t2"]})
    AB = ["A", "B"]
    return [rf.lfcVsFirst, _err(lambda: simTPM(b2, AB, de=row("DTU", 1.0, "t1;t2"))), _err(lambda: simTPM(b2, AB, de=row("DTEDTU", 1.0, "t1;t2"))), _err(lambda: simTPM(b2, AB, de=row("DTUswap", np.nan, "t1;t1"))), _err(lambda: simTPM(b2, AB, de=row("DTE", 0.0, None))), _err(lambda: simTPM(b2, ["A", "B", "C"], de=sw))]


@case
def review_atac_short_chrM():
    fa = _write_genome({"chr1": "ACGTTGCA" * 2500, "chrM": "ACGTACGTACGTACGTACGTA"})
    sp = atacSampler(fa, pd.DataFrame({"chr": ["chr1"], "summit": [10000]}), n_proposals=20)
    e = _err(lambda: simATAC(sp, [1], output_prefix("m"), library_size=100, mito_fraction=0.1))
    r = simATAC(sp, [1], output_prefix("m"), library_size=100)
    return [e, r, r.attrs["chrM"]]


@case
def review_atac_gc():
    fa = _write_genome({"chr1": "G" * 10000, "chr2": "A" * 10000})
    sp = atacSampler(fa, pd.DataFrame({"chr": ["chr1", "chr1"], "summit": [2500, 7500]}), n_proposals=50)
    gc = [1.0] * 20 + [100.0]
    e = _err(lambda: simATAC(sp, [1, 1], output_prefix("g"), library_size=100, frip=0.1, gc_bias=gc))
    p = output_prefix("g")
    r = simATAC(sp, [1, 1], p, library_size=3000, frip=0.2, gc_bias=gc, truth_in_read_names=True)
    return [sp.bg, sp.rho, e, r, r.attrs["pi.sig"], output_md5(p)]


@case
def rerun_design_redraw():
    bt = pd.DataFrame({"TranscriptID": [f"t{i}" for i in range(1, 401)], "GeneID": [f"g{i}" for i in range(1, 201) for _ in range(2)], "Baseline": [2.0, 1.0] * 200})
    r = simTPM(bt, ["A", "B", "C"], de=dict(DTEDTU=dict(prop=0.3, lfc=2), DTUswap=dict(prop=0.3)), library_size=1e6)
    b3 = pd.DataFrame({"TranscriptID": ["t1", "t2", "u1"], "GeneID": ["g", "g", "h"], "Baseline": [2.0, 1.0, 1.0]})
    df = pd.DataFrame({"GeneID": pd.Categorical(["g", "h"]), "level": pd.Categorical(["B", "B"]), "case": pd.Categorical(["DTU", "DTE"]), "lfc": [1.0, -1.0], "isoform": pd.Categorical(["t1", None])})
    return [r.design, r.tpm, simTPM(b3, ["A", "B"], de=df).design]


@case
def rerun_simFASTQ_publish():
    h = [x.split("|") for x in scanFasta(TOY)["TranscriptID"]]
    b = pd.DataFrame({"TranscriptID": [x[0] for x in h], "GeneID": [x[1] for x in h], "Baseline": [1.0, 2, 3, 4]})
    s = simTPM(b, ["x", "y"], de={}, library_size=500)
    d = os.path.join(tempfile.mkdtemp(), "fq")
    simFASTQ(s, TOY, d, duplication_rate=0.3, umi_length=6)
    with open(os.path.join(d, "notes.txt"), "w") as fh:
        fh.write("mine\n")
    before = dir_md5(d)
    sx = copy.copy(s)
    sx.library_size = np.array(s.library_size, dtype=float)
    sx.library_size[1] = np.nan
    failed = _err(lambda: simFASTQ(sx, TOY, d)) != "ok"
    same = dir_md5(d) == before
    s.library_size = np.full(len(s.library_size), 400.0)
    f = simFASTQ(s, TOY, d)
    return [failed, same, [os.path.basename(v) for v in f.values()], sortStrings(os.listdir(d)), dir_md5(d)]
