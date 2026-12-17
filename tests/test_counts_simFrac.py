"""Port of SIRAT-release/tests/counts-simFrac.R."""

import numpy as np
import pandas as pd
from rhelpers import expectError, near

from sirat import set_seed, simAbundance, simCounts, simFrac, simParams
from sirat.pcr import _rhoForDuplication, pcrMoments
from sirat.simCounts import SimCounts


def identicalParams(x, y):
    """identical() of two simParams lists (values are scalars, vectors, named vectors or NULL)"""
    if type(x) is not type(y) or list(x) != list(y):
        return False
    for k in x:
        u, v = x[k], y[k]
        if isinstance(u, pd.Series) or isinstance(v, pd.Series):
            ok = isinstance(u, pd.Series) and isinstance(v, pd.Series) and u.equals(v) and u.index.equals(v.index)
        elif u is None or v is None:
            ok = u is None and v is None
        else:
            ok = np.array_equal(u, v)
        if not ok:
            return False
    return True


def test_simFrac():
    a = simAbundance(np.repeat(["A", "B"], 3), ngenes=10, de=dict(prop=0.2, lfc=1))
    set_seed(1)
    f = simFrac(a)
    set_seed(1)
    s = simCounts(a, simParams(duplication_rate=0.9), library_size=2e8)
    assert isinstance(f, SimCounts) and f.counts.equals(s.counts / 10) and near(f.mu, s.mu / 10, 1e-12) and f.deVsFirst.equals(a.deVsFirst)
    assert identicalParams(f.params, simParams()) and near(f.samples["library.size"], 2e7 * a.size, 1e-12) and near(f.mu.sum(axis=0), 2e7 * a.size, 1e-12)
    set_seed(2)
    p = simParams(duplication_rate=pd.Series({"A": 0.2, "B": 0.5}))
    f = simFrac(a, p, size=4)
    set_seed(2)
    s = simCounts(a, simParams(duplication_rate=pd.Series({"A": 0.8, "B": 0.875})), library_size=8e7)
    assert f.counts.equals(s.counts / 4) and identicalParams(f.params, p)
    set_seed(3)
    f = simFrac(a, library_size=1e4, size=5, composition="rescale")
    c = f.counts.to_numpy()
    assert f.composition == "rescale" and np.all(f.samples["library.size"] == 1e4) and near(c.sum(axis=0), np.repeat(1e4, 6), 0.05) and np.all(c * 5 == np.round(c * 5))

    a1 = simAbundance(["A"] * 200, ngenes=300, effects="reference")
    set_seed(4)
    f = simFrac(a1, simParams(mean=np.log(1e-6), var=0), library_size=1e5, size=10)
    c = f.counts.to_numpy()
    m = c.mean(axis=1)
    v = c.var(axis=1, ddof=1)
    om = 1 + (1 + pcrMoments(0.8, 12)["kappa"]) / _rhoForDuplication(0.9, 0.8, 12)
    assert near(np.median((v / m)[m > 5]), om / 10, 0.1)
    expectError(lambda: simFrac(a, size=1), "size must be one integer greater than 1")
    expectError(lambda: simFrac(a, size=2.5), "size must be one integer greater than 1")
    expectError(lambda: simFrac(a, size=[10, 10]), "size must be one integer greater than 1")
    expectError(lambda: simFrac(a, simParams(duplication_rate=pd.Series({"A": np.nan, "B": 0.3}))), "NA")
