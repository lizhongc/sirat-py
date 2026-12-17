"""readRDS() for the data SIRAT stores as .rds (the built-in salmon baselines, GENCODE tables):
R's serialization format (XDR, versions 2 and 3; gzip, bzip2 or xz compressed) for vectors,
lists, attributes and the ALTREP forms R writes for them. Values come back as in sirat._rdata:
named list -> RList, data.frame -> DataFrame, vectors -> 1-D ndarray (a Python scalar if length 1
and no dim), arrays -> F-ordered ndarray; strings NA -> None; names and dimnames of atomic vectors
are dropped, as in _rdata."""

import bz2
import gzip
import lzma
import struct

import numpy as np
import pandas as pd

from ._rdata import RList, _CLASSES

NA_INT = -2147483648


class _Reader:
    def __init__(self, data):
        self.b = data
        self.i = 0
        self.refs = []

    def int(self):
        v = struct.unpack_from(">i", self.b, self.i)[0]
        self.i += 4
        return v

    def length(self):
        n = self.int()
        if n == -1:
            hi, lo = self.int(), self.int()
            n = (hi << 32) + lo
        return n

    def item(self):
        flags = self.int()
        t = flags & 0xFF
        has_attr = bool(flags & (1 << 9))
        has_tag = bool(flags & (1 << 10))
        if t == 254:
            return None
        if t == 255:
            k = flags >> 8
            if k == 0:
                k = self.int()
            return self.refs[k - 1]
        if t in (242, 241, 253, 251, 252):
            return None
        if t == 1:
            s = self.item()
            self.refs.append(s)
            return s
        if t == 2:
            out = []
            while True:
                if has_attr:
                    self.item()
                tag = self.item() if has_tag else None
                out.append((tag, self.item()))
                flags = self.int()
                t = flags & 0xFF
                if t == 254:
                    return _Pairlist(out)
                if t != 2:
                    raise ValueError("unsupported pairlist tail in .rds")
                has_attr = bool(flags & (1 << 9))
                has_tag = bool(flags & (1 << 10))
        if t == 9:
            n = self.int()
            if n == -1:
                return None
            s = self.b[self.i:self.i + n].decode("utf-8", errors="replace")
            self.i += n
            return s
        if t == 238:
            info = self.item()
            state = self.item()
            attr = self.item()
            v = _altrep(info, state)
            return _Obj(v, dict(attr) if attr else {})
        if t in (10, 13):
            n = self.length()
            v = np.frombuffer(self.b, dtype=">i4", count=n, offset=self.i).astype(np.int64)
            self.i += 4 * n
            v = _ints(v, logical=(t == 10))
        elif t == 14:
            n = self.length()
            v = np.frombuffer(self.b, dtype=">f8", count=n, offset=self.i).astype(float)
            self.i += 8 * n
        elif t == 16:
            n = self.length()
            v = np.array([self.item() for _ in range(n)], dtype=object)
        elif t in (19, 20):
            n = self.length()
            v = [self.item() for _ in range(n)]
        else:
            raise ValueError(f"unsupported R object type {t} in .rds")
        attr = dict(self.item()) if has_attr else {}
        return _Obj(v, attr)


class _Pairlist(list):
    pass


class _Obj:
    def __init__(self, v, attr):
        self.v = v
        self.attr = attr


def _ints(v, logical):
    if (v == NA_INT).any():
        f = v.astype(float)
        f[v == NA_INT] = np.nan
        return np.array([None if np.isnan(x) else bool(x) for x in f], dtype=object) if logical else f
    return v.astype(bool) if logical else v.astype(np.int32)


def _altrep(info, state):
    cls = info[0][1] if isinstance(info, list) else None
    if cls == "compact_intseq":
        n, start, inc = (float(x) for x in _value(state))
        return (start + inc * np.arange(int(n))).astype(np.int32)
    if cls == "compact_realseq":
        n, start, inc = (float(x) for x in _value(state))
        return start + inc * np.arange(int(n))
    if cls in ("wrap_integer", "wrap_real", "wrap_logical", "wrap_string", "wrap_list", "wrap_raw", "wrap_complex"):
        return state.v[0].v
    if cls == "deferred_string":
        x = state[0][1] if isinstance(state, list) else state
        return np.array([_fmt(a) for a in np.asarray(_value(x)).reshape(-1)], dtype=object)
    raise ValueError(f"unsupported ALTREP class {cls} in .rds")


def _fmt(a):
    from ._rbase import asCharacter
    return asCharacter(a)


def _value(o):
    return o.v if isinstance(o, _Obj) else o


def _convert(o):
    if o is None or isinstance(o, str):
        return o
    if isinstance(o, _Pairlist):
        return RList({(k or "").replace(".", "_"): _convert(v) for k, v in o})
    v, a = o.v, o.attr
    cls = list(_value(a.get("class"))) if a.get("class") is not None else []
    names = _value(a.get("names"))
    if isinstance(v, list):
        vals = [_convert(x) for x in v]
        if "data.frame" in cls:
            df = pd.DataFrame({n: (np.atleast_1d(x) if not isinstance(x, pd.Categorical) else x) for n, x in zip(names, vals)})
            rn = _value(a.get("row.names"))
            if rn is not None and rn.dtype == object:
                df.index = list(rn)
            return df
        if names is None:
            return vals
        out = _CLASSES.get(cls[0], RList)() if cls else RList()
        for n, x in zip(names, vals):
            out[n.replace(".", "_")] = x
        return out
    if a.get("levels") is not None:
        return pd.Categorical.from_codes(np.where(np.isnan(v.astype(float)), -1, v.astype(float) - 1).astype(np.int64), categories=list(_value(a["levels"])))
    dim = _value(a.get("dim"))
    if dim is not None and len(dim) > 1:
        return np.asarray(v).reshape([int(d) for d in dim], order="F")
    if v.size == 1 and dim is None and names is None:
        x = v[0]
        return x.item() if hasattr(x, "item") else x
    return v


def readRDS(path):
    with open(path, "rb") as f:
        head = f.read(6)
    opener = gzip.open if head[:2] == b"\x1f\x8b" else bz2.open if head[:3] == b"BZh" else lzma.open if head[:6] == b"\xfd7zXZ\x00" else open
    with opener(path, "rb") as f:
        data = f.read()
    if data[:2] != b"X\n":
        raise ValueError(f"{path} is not an XDR .rds file")
    r = _Reader(data)
    r.i = 2
    version = r.int()
    r.int()
    r.int()
    if version == 3:
        n = r.int()
        r.i += n
    return _convert(r.item())
