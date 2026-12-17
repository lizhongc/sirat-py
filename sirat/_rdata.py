"""R lists in Python, and the built-in data exported from the R package (decision D4).

RList is the Python form of an R named list: a dict whose keys are R's names with "." replaced by
"_", readable as attributes too (x.duplication_rate). R classes are subclasses (SimParams, ...),
so inherits(x, "simParams") is isinstance(x, SimParams). R lists are values: ported code copies
an RList (x.copy()) before changing it, where R would copy on modify.

decode() turns the typed JSON of data-raw/rjson.R into Python values:
  NULL -> None; named list -> RList (class attribute -> registered subclass); unnamed list -> list;
  data.frame -> pandas DataFrame (columns keep R's names); factor -> pandas Categorical;
  atomic vector -> 1-D ndarray (float64, int32, bool, object for strings), or a Python scalar if
  it has length 1 and no dim; arrays -> F-ordered ndarray. Names and dimnames of atomic values are
  dropped (the data only use them as numbers).
"""

import gzip
import json
import math
from importlib import resources

import numpy as np
import pandas as pd


class RList(dict):
    """an R named list"""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None

    def __setattr__(self, k, v):
        self[k] = v

    def copy(self):
        return type(self)(self)

    def __repr__(self):
        return f"{type(self).__name__}({dict.__repr__(self)})"


_CLASSES = {}


def rclass(name):
    """class decorator: register an RList subclass as the Python form of R class `name`"""
    def deco(cls):
        _CLASSES[name] = cls
        return cls
    return deco


def _atom(v):
    if v is None:
        return None
    if isinstance(v, str):
        return {"NaN": math.nan, "Inf": math.inf, "-Inf": -math.inf}.get(v, v)
    return v


def _vector(r):
    t = r["type"]
    v = [_atom(x) for x in r["value"]]
    if "levels" in r:
        codes = np.array([-1 if x is None else x - 1 for x in v], dtype=np.int64)
        return pd.Categorical.from_codes(codes, categories=r["levels"])
    if t == "double":
        a = np.array([math.nan if x is None else x for x in v], dtype=float)
    elif t == "integer":
        a = np.array(v, dtype=float) if None in v else np.array(v, dtype=np.int32)
    elif t == "logical":
        a = np.array(v, dtype=object) if None in v else np.array(v, dtype=bool)
    elif t == "character":
        a = np.array(v, dtype=object)
    else:
        raise ValueError(f"cannot decode an R vector of type {t}")
    dim = r.get("dim")
    if dim is not None and len(dim) > 1:
        return a.reshape(dim, order="F")
    if a.size == 1 and dim is None:
        return a[0].item() if hasattr(a[0], "item") else a[0]
    return a


def decode(r):
    t = r["type"]
    if t == "NULL":
        return None
    if t == "list":
        vals = [decode(x) for x in r["value"]]
        cls = r.get("class") or []
        if "data.frame" in cls:
            cols = {n: (np.atleast_1d(v) if not isinstance(v, pd.Categorical) else v) for n, v in zip(r["names"], vals)}
            df = pd.DataFrame(cols)
            if "row.names" in r:
                df.index = [str(x) for x in r["row.names"]]
            return df
        names = r.get("names")
        if names is None:
            return vals
        out = _CLASSES.get(cls[0], RList)() if cls else RList()
        for n, v in zip(names, vals):
            out[n.replace(".", "_")] = v
        return out
    return _vector(r)


_SYSDATA = None


def sysdata():
    """the built-in data of R/sysdata.rda: .qualityProfiles, .atacPresets and the four gene
    baselines, as an RList (names without the leading dot: qualityProfiles, atacPresets, ...)"""
    global _SYSDATA
    if _SYSDATA is None:
        with resources.files("sirat").joinpath("data/sysdata.json.gz").open("rb") as f:
            with gzip.open(f, "rt") as g:
                d = decode(json.load(g))
        _SYSDATA = RList({k.lstrip("_"): v for k, v in d.items()})
    return _SYSDATA
