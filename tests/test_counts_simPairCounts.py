"""Port of SIRAT-release/tests/counts-simPairCounts.R."""

import numpy as np
import pandas as pd
from rhelpers import expectError, near
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import norm

from sirat import set_seed, simAbundance, simCounts, simPairCounts
from sirat.simPairCounts import SimPairCounts


def isInteger(df):
    return all(np.issubdtype(t, np.integer) for t in df.dtypes)


def var(x):
    return np.var(np.asarray(x, dtype=float), ddof=1)


def sd(x):
    return np.std(np.asarray(x, dtype=float), ddof=1)


A = simAbundance(pd.Categorical(np.repeat(["A", "B"], 4)), ngenes=2000, de=dict(prop=0))
G3 = pd.Categorical(np.repeat(["A", "B", "C"], 3))
A3 = simAbundance(G3, ngenes=1000, de=dict(prop=0))


def test_matches_simCounts():
    a = A
    set_seed(1)
    p = simPairCounts(a, library_size=1e6)
    set_seed(1)
    s = simCounts(a, library_size=1e6)
    assert isinstance(p, SimPairCounts) and isInteger(p.A1) and isInteger(p.A2) and p.A1.shape == (2000, 8) and not p.A1.isna().any().any()
    A1, A2, tot = p.A1.to_numpy(), p.A2.to_numpy(), p.total.to_numpy()
    assert np.all(A1 + A2 == tot) and np.all(A1 >= 0) and np.all(A2 >= 0) and np.all(A1[tot == 0] == 0)
    assert p.total.equals(s.counts) and p.counts.counts.equals(s.counts) and p.A1.index.equals(s.counts.index) and p.A1.columns.equals(s.counts.columns) and p.group.equals(a.group)
    assert list(p.ratioVsFirst.columns) == ["B"] and p.ratioDEVsFirst.equals(p.ratioVsFirst != 0) and p.ratioDEVsFirst.to_numpy().sum() == 200
    assert np.all(np.abs(p.ratioVsFirst.to_numpy()[p.ratioDEVsFirst.to_numpy()]) == 1) and np.all(p.ratio["A"] == 0)
    assert near(p.pi, 2 ** p.eta / (1 + 2 ** p.eta), 1e-12) and near(p.sigma, np.full((2000, 8), 0.3), 1e-12)


def test_binomial_without_overdispersion():
    set_seed(2)
    p0 = simPairCounts(A, ratio=dict(prop=0), sigma=0, library_size=2e7)
    tot = p0.total.to_numpy()
    k = tot > 50
    z = (p0.A1.to_numpy()[k] - tot[k] / 2) / np.sqrt(tot[k] / 4)
    assert np.all(p0.pi == 0.5) and np.all(p0.ratioVsFirst == 0) and abs(np.mean(z)) < 0.05 and abs(var(z) - 1) < 0.05


def test_overdispersion():
    set_seed(3)
    rho = (quad(lambda x: expit(x * np.log(2)) ** 2 * norm.pdf(x, 0, 0.6), -np.inf, np.inf)[0] - 0.25) / 0.25
    p2 = simPairCounts(simAbundance(pd.Categorical(["A"] * 2), ngenes=20000, de=dict(prop=0)), ratio=dict(prop=0), sigma=0.6, library_size=2e7)
    tot = p2.total.to_numpy()
    k = (tot >= 100) & (tot <= 300)
    zz = (p2.A1.to_numpy()[k] - tot[k] / 2) / np.sqrt(tot[k] / 4 * (1 + (tot[k] - 1) * rho))
    assert near(sd(p2.eta.to_numpy()), 0.6, 0.01) and abs(var(zz) - 1) < 0.05


def test_three_groups():
    set_seed(4)
    p3 = simPairCounts(A3, ratio=dict(prop={"C": 0.2, "B": 0.1}, lfc={"B": 1, "C": 2}), sigma={"B": 0.5, "A": 0.2, "C": 0.3}, library_size=1e6)
    assert list(p3.ratioVsFirst.columns) == ["B", "C"] and np.all(p3.ratioDEVsFirst.sum(axis=0).to_numpy() == [100, 200]) and near(p3.sigma.iloc[0], np.repeat([0.2, 0.5, 0.3], 3), 1e-12)
    rv, de = p3.ratioVsFirst, p3.ratioDEVsFirst
    assert np.all(np.abs(rv["B"].to_numpy()[de["B"].to_numpy()]) == 1) and np.all(np.abs(rv["C"].to_numpy()[de["C"].to_numpy()]) == 2)
    set_seed(4)
    assert simPairCounts(A3, ratio=dict(prop=[0.1, 0.2], lfc=[1, 2]), sigma=[0.2, 0.5, 0.3], library_size=1e6).A1.equals(p3.A1)


def test_tau():
    set_seed(5)
    pt = simPairCounts(A3, ratio=dict(prop=0), sigma=0.3, tau=0.5, library_size=1e6)
    s1 = pt.sigma.iloc[:, 0].to_numpy()
    assert near(np.median(s1), 0.3, 0.05) and near(sd(np.log(s1)), 0.5, 0.05) and near(s1, pt.sigma.iloc[:, 8], 1e-12)


def test_ratio_matrix_and_errors():
    m = np.zeros((1000, 3))
    m[:10, 1] = 1.5
    set_seed(6)
    pm = simPairCounts(A3.abundance, ratio=m, group=G3, library_size=1e6)
    assert pm.ratioDEVsFirst["B"].sum() == 10 and pm.ratioDEVsFirst["C"].sum() == 0 and pm.counts.deVsFirst is None
    m[0, 1] = 2000
    set_seed(7)
    pb = simPairCounts(A3.abundance, ratio=m, group=G3, library_size=1e6)
    isB = np.asarray(G3 == "B")
    assert not pb.A1.isna().any().any() and not pb.pi.isna().any().any()
    assert np.all(pb.pi.to_numpy()[0, isB] == 1) and np.all(pb.A1.to_numpy()[0, isB] == pb.total.to_numpy()[0, isB])
    expectError(lambda: simPairCounts(A3.abundance), "group is needed")
    expectError(lambda: simPairCounts(A3, sigma=-1), "sigma must be non-negative")
    expectError(lambda: simPairCounts(A3, sigma=[0.1, 0.2]), "one per group")
    expectError(lambda: simPairCounts(A3, sigma={"A": 0.1, "B": 0.2, "D": 0.3}), "names of sigma")
    expectError(lambda: simPairCounts(A3, tau=-1), "tau")
    expectError(lambda: simPairCounts(A3, ratio=np.zeros((10, 3))), "ratio matrix")
    expectError(lambda: simPairCounts(A3, ratio=dict(prop={"B": 0.1, "D": 0.1})), "ratio$prop names")
