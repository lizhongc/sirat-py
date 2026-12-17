"""Compare each Python case in tests/golden/cases.py with R's output in tests/golden/expected/."""

import warnings

import numpy as np
import pytest

from cases import CASES
from golden import DATA, EXPECTED, compare, load
from sirat._rstats import set_seed

NAMES = sorted(p.stem for p in EXPECTED.glob("*.json") if not p.stem.startswith("replay_"))


def _local(v):
    if isinstance(v, str) and v.startswith("/") and "tests/golden/data/" in v:
        return str(DATA / v.split("tests/golden/data/")[-1])
    if isinstance(v, dict):
        return {k: _local(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_local(x) for x in v]
    return v


@pytest.mark.parametrize("name", NAMES)
def test_golden(name):
    if name not in CASES:
        pytest.skip("no Python twin yet")
    case = CASES[name]
    fun, opts = case if isinstance(case, tuple) else (case, {})
    r = _local(load(name))
    if r["seed"] is not None:
        set_seed(r["seed"])
    err = None
    value = None
    with warnings.catch_warnings(record=True) as w, np.errstate(all="ignore"):
        warnings.simplefilter("always")
        try:
            value = fun()
        except (ValueError, RuntimeError, OSError) as e:
            err = str(e)
    msgs = [str(x.message) for x in w]
    problems = []
    if err != r["error"]:
        problems.append(f"error: Python {err!r}, R {r['error']!r}")
    if msgs != r["warnings"]:
        problems.append(f"warnings: Python {msgs}, R {r['warnings']}")
    if r["error"] is None and err is None:
        compare(r["value"], value, rtol=opts.get("rtol", 0.0), out=problems)
    assert not problems, "\n".join(problems)
