"""Port of SIRAT-release/tests/counts-simCounts.R."""

import numpy as np
import pandas as pd
from rhelpers import expectError, near

from sirat import set_seed, simAbundance, simCounts, simParams
from sirat.pcr import _rhoForDuplication, pcrMoments
from sirat.simCounts import SimCounts


def isInteger(df):
    return all(np.issubdtype(t, np.integer) for t in df.dtypes)


def test_basic():
    set_seed(4)
    a = simAbundance(np.repeat(["A", "B", "C"], [3, 3, 4]), ngenes=500, effects="reference")
    s = simCounts(a)
    assert isinstance(s, SimCounts) and isInteger(s.counts) and s.counts.shape == (500, 10) and not s.counts.isna().any().any()
    assert list(s.lfc.columns) == ["A", "B", "C"] and s.samples["group"].array.equals(a.group) and near(s.counts.mean(axis=0), 2e7 * a.size / 500, 0.05)
    assert s.deVsFirst.equals(a.deVsFirst) and s.lfcVsFirst.equals(a.lfcVsFirst) and np.array_equal(s.size, a.size)
    s = simCounts(a.abundance)
    assert s.lfc is None and "group" not in s.samples.columns and s.size is None and s.deVsFirst is None and s.counts.shape == (500, 10)
    ab = simAbundance(np.repeat(["A", "B"], 2), ngenes=100, batch=np.tile(["b1", "b2"], 2))
    assert simCounts(ab).blfc.equals(ab.blfc)
    expectError(lambda: simCounts(a.abundance * 2), "sum to 1")
    set_seed(3)
    expectError(lambda: simCounts(simAbundance(["A", "B"], ngenes=2), library_size=1e10), "largest R integer")
    expectError(lambda: simCounts(np.full((2, 2), -1.0)), "non-negative")
    expectError(lambda: simCounts(a, params=dict(mean=1)), "simParams")


def test_dispersion():
    set_seed(5)
    s = simCounts(simAbundance(["A"] * 2, ngenes=100, effects="reference"), params=simParams(trend="inverse", mean=-3))
    assert near(s.phi, (1 + 1 / s.mu.to_numpy()) * np.exp(-3) * s.delta[:, None], 1e-10)
    for dd in ["invchisq", "lognormal"]:
        set_seed(6)
        s = simCounts(simAbundance(["A"] * 2, ngenes=20000, effects="reference"), params=simParams(dd, mean=-3, var=0.4))
        ld = np.log(s.delta)
        assert near(np.mean(ld), 0, 0.01) and near(np.var(ld, ddof=1), 0.4, 0.05) and near(np.mean(np.log(s.phi.iloc[:, 0])), -3, 0.01)


def test_var_zero_and_extreme():
    set_seed(13)
    assert np.all(simCounts(simAbundance(["A"] * 4, ngenes=500, effects="reference"), params=simParams(var=0)).delta == 1)
    for dd in ["invchisq", "lognormal", "PTIII"]:
        assert not simCounts(simAbundance(["A"] * 4, ngenes=2000, effects="reference"), params=simParams(dd, trend="inv-sq", var=5)).counts.isna().any().any()


def test_group_means():
    set_seed(16)
    a = simAbundance(np.repeat(["A", "B"], 3), ngenes=500, de=dict(prop=0), effects="reference")
    for s in [simCounts(a, params=simParams(mean=pd.Series({"B": -2.0, "A": -3.0}))), simCounts(a.abundance, params=simParams(mean=[-3, -2]), group=a.group)]:
        phi = s.phi.to_numpy()
        assert near(phi[:, 3] / phi[:, 0], np.repeat(np.exp(1), 500), 1e-10) and near(phi[:, 1] / phi[:, 0], np.ones(500), 1e-10)
    expectError(lambda: simCounts(a.abundance, params=simParams(mean=[-3, -2])), "group is needed")
    expectError(lambda: simCounts(a, params=simParams(mean=[-3, -2, -1])), "one value per group")
    expectError(lambda: simCounts(a, params=simParams(mean=pd.Series({"A": -3.0, "C": -2.0}))), "group levels")


def test_noisy():
    set_seed(9)
    s = simCounts(simAbundance(np.repeat(["A", "B"], 3), ngenes=200, effects="reference"), params=simParams(trend="inv-sq", k=4, noisy=6))
    k = s.samples["k"].to_numpy()
    assert near(s.phi.iloc[:, 5] / s.phi.iloc[:, 4], np.repeat(4, 200), 1e-10) and k.dtype == np.float64 and np.array_equal(k, [1, 1, 1, 1, 1, 4])
    expectError(lambda: simCounts(simAbundance(["A"] * 3, ngenes=10), params=simParams(k=2, noisy=4)), "noisy")


def vratio(s, j, omega):
    j = np.asarray(j, dtype=bool)
    c = s.counts.to_numpy()[:, j].astype(float)
    m = c.mean(axis=1)
    v = c.var(axis=1, ddof=1)
    ok = m > 5
    return np.median(v[ok] / (omega * m[ok] + s.phi.to_numpy()[ok, np.flatnonzero(j)[0]] * m[ok] ** 2))


def test_variance_trends():
    for tr in ["null", "inverse", "inv-sq"]:
        set_seed(7)
        s = simCounts(simAbundance(["A"] * 400, ngenes=300, effects="reference"), params=simParams(trend=tr, var=0), library_size=1e6)
        assert near(vratio(s, np.repeat(True, 400), 1), 1, 0.1)


OM = 1 + (1 + pcrMoments(0.8, 12)["kappa"]) / _rhoForDuplication(0.5, 0.8, 12)


def test_duplication_variance():
    set_seed(8)
    s = simCounts(simAbundance(["A"] * 300, ngenes=300, effects="reference"), params=simParams(mean=np.log(1e-4), var=0, duplication_rate=0.5), library_size=1e6)
    assert near(vratio(s, np.repeat(True, 300), OM), 1, 0.15)


def test_duplication_per_group():
    set_seed(17)
    a = simAbundance(np.repeat(["A", "B"], 200), ngenes=300, de=dict(prop=0), effects="reference")
    s = simCounts(a, params=simParams(mean=np.log(1e-4), var=0, duplication_rate=pd.Series({"A": np.nan, "B": 0.5})), library_size=1e6)
    assert near(vratio(s, a.group == "A", 1), 1, 0.15) and near(vratio(s, a.group == "B", OM), 1, 0.15)
    expectError(lambda: simCounts(a, params=simParams(duplication_rate=0.3, pcr_cycles=[0, 12, 5])), "one value per group")
    set_seed(16)
    r0 = simCounts(a, params=simParams(pcr_cycles=0))
    set_seed(16)
    assert r0.counts.equals(simCounts(a, params=simParams(pcr_cycles=20, pcr_efficiency=0.5)).counts)


def test_extreme_duplication_and_library_size():
    set_seed(15)
    s = simCounts(simAbundance(["A"] * 3, ngenes=50), params=simParams(duplication_rate=1 - 1e-9), library_size=10)
    assert not s.counts.isna().any().any() and np.all(s.counts.to_numpy() >= 0)

    ab = simAbundance(np.repeat(["A", "B"], 2), ngenes=100)
    set_seed(10)
    r1 = simCounts(ab, params=simParams(duplication_rate=0.3, pcr_cycles=5))
    set_seed(10)
    assert r1.counts.equals(simCounts(ab, params=simParams(duplication_rate=0.3, pcr_cycles=5)).counts)
    a3 = simAbundance(["A"] * 3, ngenes=50, effects="reference")
    assert near(simCounts(a3, library_size=[1e6, 2e6, 3e6]).samples["library.size"], [1e6, 2e6, 3e6], 1e-12)
    assert near(simCounts(a3.abundance.iloc[:, :2], params=simParams(), library_size=[1e6, 3e6]).samples["library.size"], [1e6, 3e6], 1e-12)
    expectError(lambda: simCounts(a3, library_size=np.repeat(1e6, 5)), "length 1 or n = 3")
    expectError(lambda: simCounts(a3, params=simParams(), library_size=[1e6, 2e6]), "length 1 or n = 3")
    expectError(lambda: simCounts(a3, library_size=[1e6, -1, 1]), "library.size")


def test_composition():
    set_seed(18)
    a = simAbundance(np.repeat(["A", "B"], 3), ngenes=1000, de=dict(prop=0.1, lfc=2), effects="reference")
    s0 = simCounts(a, library_size=1e7, composition="rescale")
    s1 = simCounts(a, library_size=1e7)
    nul = ~a.deVsFirst["B"].to_numpy()
    assert [s1.composition, s0.composition] == ["fixnull", "rescale"]
    assert near(s1.mu.to_numpy()[nul, :], np.tile((a.baseline[nul] * 1e7)[:, None], (1, 6)), 1e-10)
    assert near(s1.samples["library.size"], 1e7 * a.size, 1e-12) and near(s1.mu.sum(axis=0), 1e7 * a.size, 1e-10) and near(s0.mu.sum(axis=0), np.repeat(1e7, 6), 1e-10)
    mu0 = s0.mu.to_numpy()
    assert near(mu0[nul, 3] / mu0[nul, 0], np.repeat(1 / a.size[3], nul.sum()), 1e-10)
    s2 = simCounts(a.abundance, library_size=1e7)
    assert near(s2.mu.sum(axis=0), np.repeat(1e7, 6), 1e-10) and s2.composition == "rescale"
    expectError(lambda: simCounts(a.abundance, composition="fixnull"), "simAbundance")
