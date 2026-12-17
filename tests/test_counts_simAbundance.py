"""Port of SIRAT-release/tests/counts-simAbundance.R."""

import numpy as np
import pandas as pd
from rhelpers import expectError, near

from sirat import set_seed, simAbundance, simCounts, simParams
from sirat.simAbundance import SimAbundance


def identical(x, y):
    """identical() for the values of simAbundance results (RList, DataFrame, array, factor, None)"""
    if x is None or y is None:
        return x is None and y is None
    if isinstance(x, dict):
        return type(x) is type(y) and list(x) == list(y) and all(identical(x[k], y[k]) for k in x)
    if isinstance(x, pd.DataFrame):
        return isinstance(y, pd.DataFrame) and x.equals(y) and x.index.equals(y.index) and x.columns.equals(y.columns)
    if isinstance(x, pd.Categorical):
        return isinstance(y, pd.Categorical) and x.equals(y)
    return np.asarray(x).dtype == np.asarray(y).dtype and np.array_equal(x, y)


def test_errors_and_default_baseline():
    expectError(lambda: simAbundance(np.repeat(list("ABCD"), 2), ngenes=100, de=dict(prop=0.1, lfc=2, dist=["null", "uniform", "normal"])), "one family for every level")
    assert simAbundance(["A", "A"]).abundance.shape[0] == 34544


def test_reference_effects():
    set_seed(4)
    a = simAbundance(np.repeat(["A", "B", "C"], [3, 3, 4]), ngenes=500, effects="reference")
    assert isinstance(a, SimAbundance) and a.abundance.shape == (500, 10) and near(a.abundance.sum(axis=0), np.ones(10), 1e-12) and np.all(a.abundance > 0)
    lfc = a.lfc.to_numpy()
    assert list(a.lfc.columns) == ["A", "B", "C"] and np.array_equal(a.deVsFirst.to_numpy(), lfc[:, 1:] != 0) and np.all(np.abs(lfc[lfc != 0]) == 2)
    ab = a.abundance.to_numpy()
    assert near(ab[:, 0], ab[:, 1], 1e-12)
    r = ab[:, 3] / ab[:, 0]
    assert near(np.log2(r[lfc[:, 1] != 0]) - np.log2(r[lfc[:, 1] == 0][0]), lfc[lfc[:, 1] != 0, 1], 1e-8)
    a2 = simAbundance(np.repeat(["A", "B"], 2), ngenes=2000, de=dict(prop=0.3, lfc=1, dist="uniform"), effects="reference")
    assert np.all(np.abs(a2.lfc.to_numpy()) <= 1) and np.sum(a2.lfc.to_numpy()[:, 1] != 0) == 600


def test_size():
    set_seed(6)
    a = simAbundance(np.repeat(["A", "B"], 3), ngenes=1000, effects="reference")
    l2 = a.lfc.to_numpy()[:, 1]
    assert near(a.size[:3], np.ones(3), 1e-12) and near(a.size[3], np.sum(a.baseline * 2 ** l2), 1e-12)
    assert near(a.abundance.to_numpy()[:, 3], a.baseline * 2 ** l2 / a.size[3], 1e-12)


def test_named_de():
    g3 = np.repeat(["A", "B", "C"], 2)
    set_seed(32)
    a1 = simAbundance(g3, ngenes=2000, de=dict(prop={"C": 0.05, "B": 0.1}, lfc={"C": 2, "B": 1}))
    set_seed(32)
    assert identical(a1, simAbundance(g3, ngenes=2000, de=dict(prop=[0.1, 0.05], lfc=[1, 2])))
    dC = a1.deVsFirst["C"].to_numpy()
    assert np.array_equal(a1.deVsFirst.sum(axis=0).to_numpy(), [200, 100]) and np.all(np.abs(a1.lfcVsFirst["C"].to_numpy()[dC]) == 2)
    expectError(lambda: simAbundance(g3, ngenes=100, de=dict(prop={"B": 0.1, "D": 0.05})), "de$prop names must be the group levels after the first: B, C")


def test_batch():
    set_seed(5)
    g = np.repeat(["A", "B"], 4)
    b = np.tile(["b1", "b2"], 4)
    ab = simAbundance(g, ngenes=1000, batch=b, be=dict(prop=0.5, lfc=1, dist="null"), effects="reference")
    blfc = ab.blfc.to_numpy()
    assert list(ab.batch.categories) == ["b1", "b2"] and np.all(blfc[:, 0] == 0) and np.sum(blfc[:, 1] != 0) == 500 and np.all(np.abs(blfc[blfc != 0]) == 1)
    assert near(ab.abundance.sum(axis=0), np.ones(8), 1e-12) and near(ab.size[1], np.sum(ab.baseline * 2 ** blfc[:, 1]), 1e-12)
    A = ab.abundance.to_numpy()
    r = np.log2(A[:, 1] / A[:, 0])
    assert near(r - r[blfc[:, 1] == 0][0], blfc[:, 1], 1e-8)
    r = np.log2(A[:, 4] / A[:, 0])
    l2 = ab.lfc.to_numpy()[:, 1]
    assert near(r - r[l2 == 0][0], l2, 1e-8)
    bm = np.zeros((1000, 2))
    bm[0, 1] = 2
    ab = simAbundance(g, ngenes=1000, de=dict(prop=0), batch=np.repeat(["b1", "b2"], 4), be=bm, effects="reference")
    A = ab.abundance.to_numpy()
    assert near(np.log2(A[0, 4] / A[0, 0]) - np.log2(A[1, 4] / A[1, 0]), 2, 1e-8)
    ab = simAbundance(g, ngenes=1000)
    assert ab.batch is None and ab.blfc is None
    expectError(lambda: simAbundance(g, ngenes=1000, batch=b[:4]), "batch")
    expectError(lambda: simAbundance(g, ngenes=1000, batch=b, be=np.zeros((1000, 3))), "be matrix")


def test_de_matrix():
    m = np.zeros((20, 2))
    m[0, 1] = 3
    a = simAbundance(np.repeat(["A", "B"], 2), ngenes=20, baseline=np.ones(20), de=m, effects="reference")
    A = a.abundance.to_numpy()
    assert near(a.lfc.to_numpy(), m, 1e-12) and near(A[1, 2] / A[0, 2], 1 / 8, 1e-12)
    expectError(lambda: simAbundance(np.repeat(["A", "B"], 2), ngenes=20, de=np.zeros((20, 3))), "de matrix")


def test_centred_effects():
    g3 = np.repeat(["A", "B", "C"], 2)
    set_seed(7)
    ar = simAbundance(g3, ngenes=1000, de=dict(prop=0.2, lfc=2), effects="reference")
    set_seed(7)
    ac = simAbundance(g3, ngenes=1000, de=dict(prop=0.2, lfc=2))
    lc, lr = ac.lfc.to_numpy(), ar.lfc.to_numpy()
    assert near(lc.max(axis=1) + lc.min(axis=1), np.zeros(1000), 1e-12) and identical(ac.deVsFirst, ar.deVsFirst) and identical(ac.lfcVsFirst, ar.lfcVsFirst)
    one = np.flatnonzero(ar.deVsFirst.sum(axis=1).to_numpy() == 1)[0]
    assert near(np.sort(np.abs(lc[one, :])), [1, 1, 1], 1e-12)
    assert near(lc[:, 1] - lc[:, 0], lr[:, 1] - lr[:, 0], 1e-12) and near(lc[:, 2] - lc[:, 0], lr[:, 2] - lr[:, 0], 1e-12)
    A = ac.abundance.to_numpy()
    r = np.log2(A[:, 2] / A[:, 0])
    assert near(r - r[ac.deVsFirst.sum(axis=1).to_numpy() == 0][0], lc[:, 1] - lc[:, 0], 1e-8)
    assert list(ac.lfcVsFirst.columns) == ["B", "C"] and ac.lfcVsFirst.index.equals(ac.lfc.index) and np.array_equal(ar.lfcVsFirst.to_numpy(), lr[:, 1:])


def test_centred_batch_and_levels():
    set_seed(8)
    ab = simAbundance(np.repeat(["A", "B"], 4), ngenes=1000, batch=np.tile(["b1", "b2"], 4))
    assert near(ab.blfc.sum(axis=1), np.zeros(1000), 1e-12) and near(ab.lfc.sum(axis=1), np.zeros(1000), 1e-12)
    expectError(lambda: simAbundance(np.repeat(["A", "B", "C"], 2), ngenes=10, effects="middle"), "arg")

    a = simAbundance(["A"] * 3, ngenes=50)
    assert np.all(a.lfc.to_numpy() == 0) and a.lfcVsFirst.shape == (50, 0) and a.deVsFirst.shape == (50, 0)
    assert simAbundance(["A", "B", "B", "C"], ngenes=100).abundance.shape == (100, 4)
    expectError(lambda: simAbundance(["A", None], ngenes=10), "NA")
    a = simAbundance(pd.Categorical(np.repeat(["A", "B"], 2), categories=["A", "B", "C"]), ngenes=100, batch=pd.Categorical(np.tile(["b1", "b2"], 2), categories=["b1", "b2", "b3"]))
    assert list(a.lfc.columns) == ["A", "B"] and list(a.group.categories) == ["A", "B"] and list(a.blfc.columns) == ["b1", "b2"]
    assert list(simCounts(a, params=simParams(mean=pd.Series({"A": -3.0, "B": -2.0}))).samples["group"].cat.categories) == ["A", "B"]
