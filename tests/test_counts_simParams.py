"""Port of SIRAT-release/tests/counts-simParams.R."""

import numpy as np
import pandas as pd
from rhelpers import expectError, near

from sirat import simAbundance, simCounts, simParams
from sirat._rstats import trigamma
from sirat.params import SimParams


def test_defaults_and_values():
    v = simParams()
    assert isinstance(v, SimParams) and [v.dist, v.trend] == ["invchisq", "null"]
    assert near([v.mean, v.var, v.k, v.pcr_cycles, v.pcr_efficiency], [np.log(0.04), trigamma(5), 1, 12, 0.8], 1e-12)
    assert v.duplication_rate is None and v.noisy is None and v.skewness is None
    w = simParams("lognormal", "inv-sq", mean=-2, var=0.5, duplication_rate=0.3, pcr_cycles=8, pcr_efficiency=0.9)
    assert [w.dist, w.trend] == ["lognormal", "inv-sq"] and near([w.mean, w.var, w.duplication_rate, w.pcr_cycles, w.pcr_efficiency], [-2, 0.5, 0.3, 8, 0.9], 1e-12)
    mean = simParams(mean=pd.Series({"A": -3.0, "B": -2.0})).mean
    assert mean.equals(pd.Series({"A": -3.0, "B": -2.0})) and list(mean.index) == ["A", "B"]
    d = simParams(duplication_rate=pd.Series({"A": np.nan, "B": 0.3}), pcr_cycles=pd.Series({"A": 0, "B": 12})).duplication_rate
    assert d.equals(pd.Series({"A": np.nan, "B": 0.3})) and list(d.index) == ["A", "B"]


def test_errors():
    expectError(lambda: simParams(trend="sqrt"), "arg")
    expectError(lambda: simParams(var=-1), "var")
    expectError(lambda: simParams("PTIII", skewness=[1, 2]), "skewness must")
    expectError(lambda: simParams("PTIII", skewness=np.inf), "skewness must")
    assert simParams("PTIII", skewness=-1).skewness == -1
    expectError(lambda: simParams(mean=np.nan), "mean")
    expectError(lambda: simParams(k=0), "k must")
    expectError(lambda: simParams(noisy=0), "noisy must")
    expectError(lambda: simParams(noisy=1.5), "noisy must")
    expectError(lambda: simParams(noisy=np.nan), "noisy must")
    assert np.array_equal(simParams(k=3, noisy=[2, 5]).noisy, [2, 5])
    expectError(lambda: simParams(pcr_efficiency=1.5), "pcr.efficiency must")
    expectError(lambda: simParams(pcr_cycles=2.5), "pcr.cycles")
    expectError(lambda: simParams(duplication_rate=0), "duplication.rate")
    expectError(lambda: simParams(duplication_rate=1), "duplication.rate")
    expectError(lambda: simParams(duplication_rate="0.3"), "duplication.rate")
    expectError(lambda: simParams(unit="exon"), "arg")
    assert simParams().unit == "transcript" and simParams(unit="gene").unit == "gene"


def edit(field, value):
    p = simParams()
    p[field] = value
    return p


def test_validation_in_simCounts():
    a = simAbundance(["A", "A"], ngenes=20)
    expectError(lambda: simCounts(a, params=edit("dist", "gamma")), "dist must be")
    expectError(lambda: simCounts(a, params=edit("dist", "logNormal")), "dist must be")
    expectError(lambda: simCounts(a, params=edit("trend", "sqrt")), "trend must be")
    expectError(lambda: simCounts(a, params=edit("trend", None)), "trend must be")
    expectError(lambda: simCounts(a, params=edit("unit", "exon")), "unit must be")
    expectError(lambda: simCounts(a, library_size=[1e6, -1]), "library.size")
