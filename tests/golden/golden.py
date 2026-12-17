"""Golden-test support: read R's expected outputs (expected/<case>.json, written by make_golden.R)
and compare a Python value with them.

R's typed form (make_golden.R, enc()):
  {"type": "NULL"}
  {"type": "double"|"integer"|"logical"|"character", "value": [...], "names", "dim", "dimnames",
   "levels", "class", "attributes"}          value: null = NA; doubles may be "NaN", "Inf", "-Inf"
  {"type": "list", "value": [...], "names", "class", "row.names", "attributes"}
  {"type": "dgCMatrix", "dim", "i", "p", "x", "dimnames"}

How Python values are matched (the conventions of the port, task_plan.md):
  atomic vector   1-D ndarray, list of scalars, scalar (length 1), pandas Series (names = index),
                  pandas Categorical or category Series (factor: levels and 1-based codes)
  matrix / array  ndarray with the same shape (values compared in column-major order), or a
                  pandas DataFrame (dimnames = index and columns)
  named vector    also a dict of scalars (names = keys)
  list            dict (named), list or tuple (unnamed), or an object with attributes; an R name
                  matches a key/attribute of the same name or with "." replaced by "_"
  data.frame      pandas DataFrame (columns by name)
  dgCMatrix       scipy.sparse matrix
  NULL            None
Types must match: integer <-> integer dtype, double <-> float, logical <-> bool, character <-> str.
An R integer may be a whole-valued float (NumPy integers have no NA), and an R double a Python
integer (Python's 1 for R's 1). Names and dimnames are checked
when the Python value can carry them (Series, DataFrame, dict). Doubles are compared exactly
unless the case gives rtol.
"""

import dataclasses
import gzip
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

from sirat._rbase import sortStrings
import numpy as np
import pandas as pd

GOLDEN = Path(__file__).resolve().parent
EXPECTED = GOLDEN / "expected"
DATA = GOLDEN / "data"


def load(name):
    with open(EXPECTED / f"{name}.json") as f:
        return json.load(f)


def output_prefix(name):
    """a fresh temporary directory and an output prefix in it (outputPrefix() in make_golden.R)"""
    return os.path.join(tempfile.mkdtemp(prefix="golden"), name)


def output_md5(prefix):
    """md5 of the decompressed content of <prefix>_*, by suffix (outputMD5() in make_golden.R)"""
    d = os.path.dirname(prefix)
    b = os.path.basename(prefix) + "_"
    out = {}
    for f in sortStrings(os.listdir(d)):
        if f.startswith(b):
            with gzip.open(os.path.join(d, f), "rb") as g:
                out[f[len(b):]] = hashlib.md5(g.read()).hexdigest()
    return out


def file_md5(path):
    """md5 of the decompressed content of one file, gzip or plain (fileMD5() in make_golden.R)"""
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    with (gzip.open if gz else open)(path, "rb") as g:
        return hashlib.md5(g.read()).hexdigest()


def dir_md5(d):
    """file_md5 of every file in directory d, by name (dirMD5() in make_golden.R)"""
    return {f: file_md5(os.path.join(d, f)) for f in sortStrings(os.listdir(d))}



def _rnum(v):
    if v is None:
        return None
    if isinstance(v, str):
        return {"NaN": math.nan, "Inf": math.inf, "-Inf": -math.inf}[v]
    return float(v)


def _is_na(x):
    if x is None or x is pd.NA:
        return True
    try:
        return isinstance(x, (float, np.floating)) and math.isnan(x)
    except TypeError:
        return False



class _Vec:
    """a Python atomic value flattened in R's order, with what it can tell about names/dims"""

    def __init__(self, values, kind, dim=None, dimnames=None, names=None, levels=None):
        self.values = values
        self.kind = kind
        self.dim = dim
        self.dimnames = dimnames
        self.names = names
        self.levels = levels


def _kind_of_dtype(dt):
    k = np.dtype(dt).kind
    return {"i": "integer", "u": "integer", "f": "double", "b": "logical", "U": "character", "S": "character"}.get(k)


def _kind_of_scalars(xs):
    kinds = set()
    for x in xs:
        if _is_na(x):
            continue
        if isinstance(x, (bool, np.bool_)):
            kinds.add("logical")
        elif isinstance(x, (int, np.integer)):
            kinds.add("integer")
        elif isinstance(x, (float, np.floating)):
            kinds.add("double")
        elif isinstance(x, str):
            kinds.add("character")
        else:
            kinds.add(type(x).__name__)
    if not kinds:
        return "na"
    if kinds == {"integer", "double"}:
        return "double"
    if len(kinds) == 1:
        return kinds.pop()
    return "mixed:" + ",".join(sorted(kinds))


def _index_names(ix):
    if isinstance(ix, pd.RangeIndex):
        return None
    return [str(v) for v in ix]


def _as_vec(py):
    """convert a Python value to _Vec, or return None if it is not atomic-like"""
    if isinstance(py, pd.Categorical) or (isinstance(py, pd.Series) and isinstance(py.dtype, pd.CategoricalDtype)):
        cat = py if isinstance(py, pd.Categorical) else py.cat
        codes = [None if c < 0 else int(c) + 1 for c in np.asarray(cat.codes)]
        names = _index_names(py.index) if isinstance(py, pd.Series) else None
        return _Vec(codes, "integer", names=names, levels=[str(v) for v in cat.categories])
    if isinstance(py, pd.DataFrame):
        a = py.to_numpy()
        kind = _kind_of_dtype(a.dtype) if a.dtype != object else _kind_of_scalars(a.reshape(-1))
        return _Vec(list(a.reshape(-1, order="F")), kind, dim=list(a.shape), dimnames=[_index_names(py.index), [str(c) for c in py.columns]])
    if isinstance(py, pd.Series):
        a = py.to_numpy()
        kind = _kind_of_dtype(a.dtype) if a.dtype != object else _kind_of_scalars(a)
        return _Vec(list(a), kind, names=_index_names(py.index))
    if isinstance(py, np.ndarray):
        kind = _kind_of_dtype(py.dtype) if py.dtype != object else _kind_of_scalars(py.reshape(-1))
        dim = list(py.shape) if py.ndim > 1 else None
        return _Vec(list(py.reshape(-1, order="F")), kind, dim=dim)
    if isinstance(py, (bool, int, float, str, np.generic)):
        return _Vec([py], _kind_of_scalars([py]))
    if isinstance(py, dict) and all(np.ndim(v) == 0 and not isinstance(v, (dict, list)) for v in py.values()):
        vals = list(py.values())
        return _Vec(vals, _kind_of_scalars(vals), names=[str(k) for k in py.keys()])
    if isinstance(py, (list, tuple)) and all(isinstance(v, (bool, int, float, str, np.generic)) or v is None for v in py):
        return _Vec(list(py), _kind_of_scalars(py))
    return None



def _pykey(obj, rname):
    """the value of the field of obj matching R's name rname, or a KeyError"""
    for k in (rname, rname.replace(".", "_")):
        if isinstance(obj, dict):
            if k in obj:
                return obj[k]
        elif hasattr(obj, k):
            return getattr(obj, k)
    raise KeyError(rname)


def _pykeys(obj):
    if isinstance(obj, dict):
        return list(obj.keys())
    if dataclasses.is_dataclass(obj):
        return [f.name for f in dataclasses.fields(obj)]
    return [k for k in vars(obj) if not k.startswith("_")]


def _cmp_values(r, v, path, rtol, out):
    rv = r["value"]
    if len(rv) != len(v.values):
        out.append(f"{path}: length {len(v.values)}, R has {len(rv)}")
        return
    t = r["type"]
    nbad = 0
    first = None
    for i, (a, b) in enumerate(zip(rv, v.values)):
        if t == "character":
            ok = (a is None and _is_na(b)) or (a is not None and not _is_na(b) and str(b) == a)
        elif t == "logical":
            ok = (a is None and _is_na(b)) or (a is not None and not _is_na(b) and bool(b) == a)
        else:
            x = _rnum(a)
            if x is None:
                ok = _is_na(b)
            elif _is_na(b):
                ok = math.isnan(x)
            else:
                y = float(b)
                if math.isnan(x):
                    ok = math.isnan(y)
                elif rtol and math.isfinite(x):
                    ok = abs(y - x) <= rtol * abs(x)
                else:
                    ok = y == x
        if not ok:
            nbad += 1
            if first is None:
                first = (i, a, b)
    if nbad:
        i, a, b = first
        out.append(f"{path}: {nbad} of {len(rv)} values differ; first at [{i}]: Python {b!r}, R {a!r}")


def _cmp_atomic(r, py, path, rtol, out):
    v = _as_vec(py)
    if v is None:
        out.append(f"{path}: R has a {r['type']} vector, Python has {type(py).__name__}")
        return
    t = r["type"]
    if "levels" in r:
        if v.levels is None:
            out.append(f"{path}: R has a factor, Python has {type(py).__name__}")
        elif v.levels != r["levels"]:
            out.append(f"{path}: levels {v.levels[:5]}, R has {r['levels'][:5]}")
    elif v.kind != t and v.kind != "na" and not (t == "integer" and v.kind == "double" and all(_is_na(x) or float(x).is_integer() for x in v.values)) and not (t == "double" and v.kind == "integer") and len(r["value"]) > 0:
        out.append(f"{path}: type {v.kind}, R has {t}")
    rdim = r.get("dim")
    if rdim is not None and len(rdim) > 1:
        if v.dim != rdim:
            out.append(f"{path}: dim {v.dim}, R has {rdim}")
            return
        if v.dimnames is not None and "dimnames" in r:
            for k, (a, b) in enumerate(zip(r["dimnames"], v.dimnames)):
                if a is not None and b is not None and [str(x) for x in a] != b:
                    out.append(f"{path}: dimnames[{k}] {b[:3]}..., R has {a[:3]}...")
    elif v.dim is not None and not (len(v.dim) == 2 and 1 in v.dim and rdim is not None):
        out.append(f"{path}: Python has dim {v.dim}, R has a vector")
        return
    if "names" in r and v.names is not None and v.names != [str(x) for x in r["names"]]:
        out.append(f"{path}: names {v.names[:5]}, R has {r['names'][:5]}")
    _cmp_values(r, v, path, rtol, out)


def compare(r, py, path="value", rtol=0.0, out=None):
    """differences between R's typed value r and the Python value py, as a list of strings"""
    if out is None:
        out = []
    t = r["type"]
    if t == "NULL":
        if py is not None:
            out.append(f"{path}: R has NULL, Python has {type(py).__name__}")
    elif t == "dgCMatrix":
        import scipy.sparse as sp
        if not sp.issparse(py):
            out.append(f"{path}: R has a sparse matrix, Python has {type(py).__name__}")
            return out
        m = sp.csc_matrix(py)
        m.sort_indices()
        if list(m.shape) != r["dim"]:
            out.append(f"{path}: dim {list(m.shape)}, R has {r['dim']}")
            return out
        for k, a in (("i", m.indices), ("p", m.indptr), ("x", m.data)):
            _cmp_values({"type": "double", "value": r[k]}, _Vec(list(a), "double"), f"{path}@{k}", rtol, out)
    elif t == "list":
        rv = r["value"]
        names = r.get("names")
        cls = r.get("class") or []
        if "data.frame" in cls:
            if not isinstance(py, pd.DataFrame):
                out.append(f"{path}: R has a data.frame, Python has {type(py).__name__}")
                return out
            cols = [str(c) for c in py.columns]
            want = [str(n) for n in names]
            if [c.replace("_", ".") for c in cols] != [n.replace("_", ".") for n in want]:
                out.append(f"{path}: columns {cols}, R has {want}")
                return out
            for n, c, sub in zip(want, py.columns, rv):
                compare(sub, py[c], f"{path}${n}", rtol, out)
            if "row.names" in r and _index_names(py.index) != [str(x) for x in r["row.names"]]:
                out.append(f"{path}: row names differ")
        elif names is not None and any(n for n in names):
            if isinstance(py, (list, tuple)) and not isinstance(py, dict):
                if len(py) != len(rv):
                    out.append(f"{path}: length {len(py)}, R has {len(rv)}")
                    return out
                for n, sub, p in zip(names, rv, py):
                    compare(sub, p, f"{path}${n}", rtol, out)
                return out
            if py is None or isinstance(py, (np.ndarray, str, int, float)):
                out.append(f"{path}: R has a named list, Python has {type(py).__name__}")
                return out
            for n, sub in zip(names, rv):
                try:
                    p = _pykey(py, n)
                except KeyError:
                    out.append(f"{path}: Python has no element {n!r}")
                    continue
                compare(sub, p, f"{path}${n}", rtol, out)
            extra = [k for k in _pykeys(py) if k not in names and k.replace("_", ".") not in names]
            if extra:
                out.append(f"{path}: Python has extra elements {extra}")
        else:
            if not isinstance(py, (list, tuple)):
                out.append(f"{path}: R has an unnamed list, Python has {type(py).__name__}")
                return out
            if len(py) != len(rv):
                out.append(f"{path}: length {len(py)}, R has {len(rv)}")
                return out
            for k, (sub, p) in enumerate(zip(rv, py)):
                compare(sub, p, f"{path}[[{k + 1}]]", rtol, out)
    else:
        _cmp_atomic(r, py, path, rtol, out)
    return out
