"""Port of SIRAT-release/tests/counts-internal.R: makeLFC, PCR, Good-Turing baselines, the
dispersion helpers of engine.R."""

import numpy as np
from rhelpers import expectError, near

from sirat import _rbase as rb
from sirat import set_seed, simParams
from sirat._rdata import RList, sysdata
from sirat._rstats import rgamma, rnorm, rpois, runif, trigamma
from sirat.baselineGene import _baselineProps as baselineProps
from sirat.baselineGene import _goodTuringProportions as goodTuring
from sirat.baselineGene import baselineQuantiles
from sirat.engine import _delta, _invchisqSkewness, _trendFactor, _trigammaInverse
from sirat.pcr import _duplicationRate as dupRate
from sirat.pcr import _rhoForDuplication as rhoFor
from sirat.pcr import pcrAmplify, pcrMoments
from sirat.simAbundance import makeLFC


def var(x):
    return np.var(np.asarray(x, dtype=float), ddof=1)


def sd(x):
    return np.std(np.asarray(x, dtype=float), ddof=1)


def rnbinom_mu(mu, size):
    """rnbinom(length(mu), mu = mu, size = size): R's rnbinom_mu draws rpois(rgamma(size, mu / size))
    element by element (0 when mu is 0); _rstats has no rnbinom, so draw it the same way"""
    out = np.empty(mu.size)
    for i, m in enumerate(mu):
        out[i] = 0 if m == 0 else rpois(1, rgamma(1, size, scale=m / size))[0]
    return out


def test_makeLFC_null_uniform_normal():
    set_seed(3)
    m = makeLFC(1000, 3, prop=0.1)
    assert m.shape == (1000, 3) and np.all(m[:, 0] == 0) and np.all((m != 0).sum(axis=0)[1:3] == 100)
    assert np.all(np.abs(m[m != 0]) == 2) and np.any(m > 0) and np.any(m < 0)
    x = makeLFC(5000, 2, prop=0.5, lfc=1.5, dist="uniform")[:, 1]
    x = x[x != 0]
    assert np.all(np.abs(x) <= 1.5) and abs(np.mean(x)) < 0.1 and near(var(x), 1.5 ** 2 / 3, 0.1)
    x = makeLFC(5000, 2, prop=0.5, lfc=2, dist="normal")[:, 1]
    x = x[x != 0]
    assert abs(np.mean(x)) < 0.1 and near(sd(x), 2, 0.05) and np.all(makeLFC(10, 1) == 0)


def test_makeLFC_per_level():
    set_seed(31)
    m = makeLFC(4000, 3, prop=[0.1, 0.05], lfc=[1, 2], dist="normal")
    assert np.sum(m[:, 1] != 0) == 400 and np.sum(m[:, 2] != 0) == 200
    assert near(sd(m[m[:, 1] != 0, 1]), 1, 0.1) and near(sd(m[m[:, 2] != 0, 2]), 2, 0.15)
    expectError(lambda: makeLFC(10, 3, dist=["null", "normal"]), "one family for every level")
    expectError(lambda: makeLFC(10, 4, dist=["null", "uniform", "normal"]), "one family for every level")


def test_makeLFC_values_and_errors():
    set_seed(5)
    m = makeLFC(1000, 3, prop=0.1, lfc=1.5, dist="uniform")
    assert near(rb.sum(m), -3.6445445863064378, 1e-12)
    assert np.array_equal(np.flatnonzero(m[:, 2] != 0)[:3] + 1, [1, 2, 25])
    assert near(m[np.flatnonzero(m[:, 1] != 0)[:2], 1], [1.294915504754, 0.338275775313], 1e-10)
    expectError(lambda: makeLFC(10, 2, prop=2), "prop")
    expectError(lambda: makeLFC(10, 2, lfc=-1), "lfc")
    expectError(lambda: makeLFC(10, 2, dist="gamma"), "dist must be")
    expectError(lambda: makeLFC(10, 3, dist=["null", "beta"]), "dist must be")
    expectError(lambda: makeLFC(10, 3, prop=[0.1, 0.2, 0.3]), "one per level after the first (2)")


def test_pcr():
    set_seed(2)
    z = pcrAmplify(np.ones(200000), 0.9, 12)
    m = pcrMoments(0.9, 12)
    assert near(np.mean(z), m["mean"], 0.01) and near(var(z), m["var"], 0.03)
    assert near(m["kappa"], (0.1 / 1.9) * (1 - 1.9 ** -12), 1e-12)
    z0 = pcrAmplify([0, 0], 0.9, 12)
    z1 = pcrAmplify([3, 5], 0.9, 0)
    assert z0.dtype == np.float64 and np.array_equal(z0, [0, 0]) and z1.dtype == np.float64 and np.array_equal(z1, [3, 5])
    assert near(pcrAmplify(2e7, 0.9, 2) / (2e7 * 1.9 ** 2), 1, 0.001)
    set_seed(3)
    z = pcrAmplify(np.repeat(1000.0, 4), p=[0.9, 0.9, 0.5, 0.5], cycles=[0, 2, 2, 0])
    assert z[0] == 1000 and z[3] == 1000 and near(z[1], 1000 * 1.9 ** 2, 0.05) and near(z[2], 1000 * 1.5 ** 2, 0.05)
    mm = pcrMoments([0.8, 0.9, 0.9], [10, 12, 0])
    assert mm.shape == (3, 3) and list(mm.columns) == ["mean", "var", "kappa"]
    assert near(mm.iloc[0], pcrMoments(0.8, 10), 1e-12) and near(mm.iloc[1], m, 1e-12) and near(mm.iloc[2], [1, 0, 0], 1e-12)


def test_duplication_rate():
    assert near(dupRate(rhoFor(0.3, 0.8, 12), 0.8, 12), 0.3, 1e-8) and near(dupRate(rhoFor(0.6, 0.7, 15), 0.7, 15), 0.6, 1e-8)
    r = rhoFor(0.3, 0.8, 0)
    assert near(1 - r * -np.expm1(-1 / r), 0.3, 1e-8) and rhoFor(0.5, 0.8, 12) < rhoFor(0.3, 0.8, 12)
    assert near(rhoFor(0.3, 0.8, 12), 1.43176, 0.003) and near(rhoFor(0.5, 0.8, 12), 0.67201, 0.003) and near(rhoFor(0.1, 0.9, 8), 4.89517, 0.003)


def test_duplication_rate_simulated():
    set_seed(5)
    C = 200000
    X = pcrAmplify(np.ones(C), 0.8, 12)
    reads = rpois(C, C / 0.5 * X / rb.sum(X))
    assert near(1 - np.sum(reads > 0) / np.sum(reads), dupRate(0.5, 0.8, 12), 0.005)


def test_good_turing_and_baselines():
    set_seed(1)
    counts = rnbinom_mu(np.tile(rb.exp(rnorm(2000, 3, 2)), 4), 5).reshape(2000, 4, order="F")
    gt = goodTuring(counts)
    x1 = counts[:, 0]
    assert near(gt.sum(axis=0), np.ones(4), 1e-12)
    assert near(gt[x1 == 0, 0], np.repeat(np.sum(x1 == 1) / np.sum(x1) / np.sum(x1 == 0), np.sum(x1 == 0)), 1e-12)
    expectError(lambda: goodTuring(np.array([[0], [1.5], [2], [10]])), "non-negative integers")

    b = baselineQuantiles(counts)
    assert list(b.keys()) == ["qgrid", "qprop", "G"] and b.G == 2000 and len(b.qgrid) == 20001
    assert len(baselineProps(None, b)) == 2000 and near(np.sum(baselineProps(500, b)), 1, 1e-12)
    assert near(baselineProps(3, [1, 1, 2]), [0.25, 0.25, 0.5], 1e-12) and len(baselineProps(None, [1, 1, 2])) == 3
    p = baselineProps(1000, None)
    assert len(p) == 1000 and near(np.sum(p), 1, 1e-12) and np.all(np.diff(p) >= 0) and np.all(p > 0)
    assert np.array_equal(p, baselineProps(1000, "basal"))
    expectError(lambda: baselineProps(4, [1, 1, 2]), "length")
    expectError(lambda: baselineProps(None, RList(qgrid=b.qgrid, qprop=b.qprop)), "ngenes must be given")
    expectError(lambda: baselineProps(100, "liver"), "arg")


def test_builtin_baselines():
    G = dict(basal=34544, H1975=34794, kidney=19785, soleus=34154)
    for n in G:
        bi = sysdata()[("h1975" if n == "H1975" else n) + "Baseline"]
        assert bi["G"] == G[n] and len(bi["qgrid"]) == 20001 and np.all(np.diff(bi["qprop"]) >= 0) and len(baselineProps(None, n)) == G[n]


def test_trigamma_inverse_and_trend():
    for x in [1e-8, 1e-3, 0.2, trigamma(5), 1, 10, 1e4, 1e8]:
        assert near(trigamma(_trigammaInverse(x)), x, 1e-6)
    mu = np.array([[4.0], [100.0]])
    assert near(_trendFactor(mu, "null"), np.ones((2, 1)), 1e-12) and near(_trendFactor(mu, "inverse"), 1 + 1 / mu, 1e-12)
    assert near(_trendFactor(mu, "inv-sq"), (1 + 1 / np.sqrt(mu)) ** 2, 1e-12)


def test_delta():
    set_seed(5)
    for dd in ["invchisq", "lognormal"]:
        dl = _delta(simParams(dd, var=0.3), 200000)
        assert abs(np.mean(np.log(dl))) < 0.01 and abs(var(np.log(dl)) - 0.3) < 0.01
    set_seed(90)
    assert np.all(_delta(simParams(var=0), 10) == 1) and np.all(_delta(simParams("PTIII", var=0), 10) == 1)
    u = runif(3)
    set_seed(90)
    assert np.array_equal(u, runif(3))


def skew(x):
    return np.mean((x - np.mean(x)) ** 3) / np.mean((x - np.mean(x)) ** 2) ** 1.5


def test_delta_skewness():
    set_seed(6)
    s0 = _invchisqSkewness(0.3)
    assert abs(skew(np.log(_delta(simParams(var=0.3), 200000))) - s0) < 0.05
    for s in [-1, 0, 1, None]:
        ld = np.log(_delta(simParams("PTIII", var=0.3, skewness=s), 200000))
        assert abs(np.mean(ld)) < 0.01 and abs(var(ld) - 0.3) < 0.01 and abs(skew(ld) - (s0 if s is None else s)) < 0.05
