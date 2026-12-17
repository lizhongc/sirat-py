"""R's base arithmetic where NumPy computes differently (R 4.6.1).

Use these in ported code instead of NumPy:
  exp, log, log1p, expm1, log2, log10  glibc libm, as R (NumPy's SIMD versions differ in the last bit),
                                       with R 4.6's shortcuts for small |x|
  sqrt                                 same values as NumPy; R's "NaNs produced" warning
  rpow(x, y)                           R's x ^ y: x*x for y == 2 (and x*x*x, x*x*x*x for y == 3, 4
                                       when |x| <= 11), else pow(); Python's ** calls pow()
  sum, mean, cumsum                    long-double accumulation, R's two-pass mean
  colSums, rowSums, colMeans, rowMeans long-double accumulation (base R; not Matrix's methods)
+, -, *, / are the same in NumPy and R. Elementwise results keep the shape of x (or of the
longer argument of rpow); R's recycling is done in column-major order.
"""

import warnings

import numpy as np
import pandas as pd

from . import _core


def _flat(x):
    return np.asarray(x, dtype=float).reshape(-1, order="F")


def _shape_like(y, *args):
    for a in args:
        a = np.asarray(a)
        if a.ndim > 1 and a.size == y.size:
            return y.reshape(a.shape, order="F")
    if all(np.ndim(a) == 0 for a in args):
        return float(y[0])
    return y


def _math1(name, x):
    y, nanflag = _core.r_math1(name, _flat(x))
    if nanflag:
        warnings.warn("NaNs produced", RuntimeWarning, stacklevel=3)
    return _shape_like(y, x)


def exp(x):
    return _math1("exp", x)


def log(x, base=None):
    """log(x) or log(x, base): R_log, and logbase (log10/log2 for base 10/2, else ratio of logs)"""
    if base is None:
        return _math1("log", x)
    if np.ndim(base) == 0 and base == 10:
        return _math1("log10", x)
    if np.ndim(base) == 0 and base == 2:
        return _math1("log2", x)
    return _math1("log", x) / _math1("log", base)


def log1p(x):
    return _math1("log1p", x)


def expm1(x):
    return _math1("expm1", x)


def log2(x):
    return _math1("log2", x)


def log10(x):
    return _math1("log10", x)


def sqrt(x):
    return _math1("sqrt", x)


def rpow(x, y):
    """R's x ^ y"""
    return _shape_like(_core.r_pow(_flat(x), _flat(y)), x, y)


def sum(x, na_rm=False):
    """sum() of doubles (long double); integers and logicals are summed exactly, as R does"""
    a = np.asarray(x)
    if a.dtype.kind in "biu":
        s = int(a.astype(np.int64).sum())
        if abs(s) > 2147483647:
            warnings.warn("integer overflow - use sum(as.numeric(.))", RuntimeWarning, stacklevel=2)
            return np.nan
        return s
    return _core.r_sum(_flat(a), bool(na_rm))


def mean(x):
    """mean() of a numeric vector (R's two-pass long-double real_mean)"""
    a = np.asarray(x)
    if a.dtype.kind in "biu":
        return float(np.longdouble(a.astype(np.int64).sum()) / a.size) if a.size else np.nan
    return _core.r_mean(_flat(a))


def cumsum(x):
    return _core.r_cumsum(_flat(x))


def _colsum(x, op, na_rm):
    a = np.asarray(x, dtype=float)
    if a.ndim != 2:
        raise ValueError("'x' must be an array of at least two dimensions")
    n, p = a.shape
    return _core.r_colsum(a.reshape(-1, order="F"), n, p, op, bool(na_rm))


def colSums(x, na_rm=False):
    return _colsum(x, 0, na_rm)


def colMeans(x, na_rm=False):
    return _colsum(x, 1, na_rm)


def rowSums(x, na_rm=False):
    return _colsum(x, 2, na_rm)


def rowMeans(x, na_rm=False):
    return _colsum(x, 3, na_rm)



class SiratWarning(UserWarning):
    """warning() of the R package"""


def warn(*args):
    """R's warning(...): message pasted as R does"""
    warnings.warn(msg(*args), SiratWarning, stacklevel=3)


def asCharacter(x):
    """as.character() of one value (numbers with 15 significant digits, fixed or scientific
    notation as R chooses)"""
    if isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return "TRUE" if x else "FALSE"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if np.isnan(x):
        return "NaN"
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    v = float(f"{x:.15g}")
    fixed = np.format_float_positional(v, trim="-")
    m, e = f"{v:.14e}".split("e")
    m = m.rstrip("0").rstrip(".")
    sci = f"{m}e{e[0]}{int(e[1:]):02d}"
    return fixed if len(fixed) <= len(sci) else sci


def msg(*args):
    """the message of stop(...) / warning(...): the arguments pasted together"""
    out = []
    for a in args:
        if isinstance(a, str):
            out.append(a)
        elif np.ndim(a) == 0:
            out.append(asCharacter(a.item() if hasattr(a, "item") else a))
        else:
            out.append("".join(asCharacter(v) for v in np.asarray(a).reshape(-1)))
    return "".join(out)


def stop(*args):
    """R's stop(...)"""
    return ValueError(msg(*args))


def isNumeric(x):
    """is.numeric(x): integer or double, not logical (None is NULL)"""
    if x is None or isinstance(x, (bool, np.bool_, str)):
        return False
    if isinstance(x, (int, float, np.integer, np.floating)):
        return True
    if isinstance(x, pd.Categorical) or isinstance(getattr(x, "dtype", None), pd.CategoricalDtype):
        return False
    try:
        a = np.asarray(x)
    except Exception:
        return False
    if a.dtype == object:
        v = [e for e in a.reshape(-1) if e is not None and e is not pd.NA]
        return len(v) > 0 and all(isinstance(e, (int, float, np.integer, np.floating)) and not isinstance(e, (bool, np.bool_)) for e in v)
    return a.dtype.kind in "iuf"


def length(x):
    """length(x)"""
    if x is None:
        return 0
    if isinstance(x, (str, bytes)) or np.ndim(x) == 0:
        return 1
    return len(x) if isinstance(x, (dict, list, tuple)) else int(np.size(x))


def dbl(x):
    """as.double(x) as a 1-D array (None and pd.NA become NaN)"""
    if np.ndim(x) == 0:
        return np.array([np.nan if x is None or x is pd.NA else x], dtype=float)
    return np.array([np.nan if v is None or v is pd.NA else v for v in np.asarray(x, dtype=object).reshape(-1, order="F")], dtype=float)


def isNA(x):
    """is.na(x) as a bool array (None, pd.NA and NaN)"""
    return np.array([v is None or v is pd.NA or (isinstance(v, (float, np.floating)) and np.isnan(v)) for v in np.asarray(x, dtype=object).reshape(-1)], dtype=bool)


def matchArg(arg, choices):
    """match.arg(arg) with choices = the default vector: None means the first choice; otherwise
    one string, matched exactly or as the unique partial match"""
    if arg is None:
        return choices[0]
    if not isinstance(arg, str):
        if length(arg) != 1:
            raise ValueError("'arg' must be of length 1")
        arg = list(arg)[0]
    if arg in choices:
        return arg
    hit = [c for c in choices if c.startswith(arg)] if arg != "" else []
    if len(hit) != 1:
        raise ValueError("'arg' should be one of " + ", ".join(f"“{c}”" for c in choices))
    return hit[0]


_ICU_ASCII = "\t\n\x0b\x0c\r _-,;:!?.'\"()[]{}@*/\\&#%`^+<=>|~$0123456789aAbBcCdDeEfFgGhHiIjJkKlLmMnNoOpPqQrRsStTuUvVwWxXyYzZ"
_PRIMARY = {}
_TERTIARY = {}
for _k, _c in enumerate(_ICU_ASCII):
    _PRIMARY[_c] = _k if not _c.isalpha() else _ICU_ASCII.index(_c.lower())
    _TERTIARY[_c] = 1 if _c.isupper() else 0


def _r_collate_c():
    import os
    for v in ("LC_ALL", "LC_COLLATE", "LANG"):
        x = os.environ.get(v)
        if x:
            return x.split(".")[0] in ("C", "POSIX")
    return True


def sortStrings(xs):
    """sort(x) for strings as R does: ICU root collation (emulated for ASCII; the locale's
    collation for other strings), or code points in the C/POSIX locale"""
    xs = list(xs)
    if _r_collate_c():
        return sorted(xs)
    if all(all(c in _PRIMARY for c in x) for x in xs):
        return sorted(xs, key=lambda x: ([_PRIMARY[c] for c in x], [_TERTIARY[c] for c in x]))
    import locale
    old = locale.setlocale(locale.LC_COLLATE)
    try:
        try:
            locale.setlocale(locale.LC_COLLATE, "")
        except locale.Error:
            return sorted(xs)
        return sorted(xs, key=locale.strxfrm)
    finally:
        locale.setlocale(locale.LC_COLLATE, old)


def collateKeys(xs):
    """sort keys of strings in R's collation (as sortStrings), for order() with several keys"""
    xs = list(xs)
    if _r_collate_c():
        return xs
    if all(all(c in _PRIMARY for c in x) for x in xs):
        return [([_PRIMARY[c] for c in x], [_TERTIARY[c] for c in x]) for x in xs]
    import locale
    old = locale.setlocale(locale.LC_COLLATE)
    try:
        try:
            locale.setlocale(locale.LC_COLLATE, "")
        except locale.Error:
            return xs
        return [locale.strxfrm(x) for x in xs]
    finally:
        locale.setlocale(locale.LC_COLLATE, old)


def matvec(A, x):
    """A %*% x for a matrix and a vector: R calls BLAS dgemv (reference BLAS: y += x[j] * A[, j],
    column by column, in double)"""
    A = np.asarray(A, dtype=float)
    y = np.zeros(A.shape[0])
    for j, v in enumerate(np.asarray(x, dtype=float).reshape(-1)):
        y = y + v * A[:, j]
    return y


def asFactor(x):
    """as.factor(x): a factor (pandas Categorical) keeps its levels; otherwise levels are the
    sorted unique values (strings in R's collation order, numbers numerically), as strings"""
    if isinstance(x, pd.Series) and isinstance(x.dtype, pd.CategoricalDtype):
        return x.array
    if isinstance(x, pd.Categorical):
        return x
    v = np.asarray(x, dtype=object).reshape(-1)
    na = isNA(v)
    vals = v[~na]
    if all(isinstance(a, str) for a in vals):
        levels = sortStrings(set(vals))
        labels = v
    elif all(isinstance(a, (bool, np.bool_)) for a in vals):
        levels = [l for l in ("FALSE", "TRUE") if l in {asCharacter(a) for a in vals}]
        labels = np.array([None if n else asCharacter(a) for a, n in zip(v, na)], dtype=object)
    else:
        num = sorted(set(float(a) for a in vals))
        isint = all(isinstance(a, (int, np.integer)) for a in vals)
        levels = [asCharacter(int(a) if isint else a) for a in num]
        labels = np.array([None if n else asCharacter(int(a) if isint else float(a)) for a, n in zip(v, na)], dtype=object)
    return pd.Categorical([None if n else l for l, n in zip(labels, na)], categories=levels)


def droplevels(f):
    """droplevels(f)"""
    return f.remove_unused_categories()


def levels(f):
    return list(f.categories)


def asInteger(f):
    """as.integer(f) of a factor: 1-based codes (NA codes -1 become 0: do not index with them)"""
    return np.asarray(f.codes, dtype=np.int64) + 1


def unique(x):
    """unique(x) in order of first appearance, as a list"""
    seen = {}
    for v in np.asarray(x, dtype=object).reshape(-1, order="F"):
        seen.setdefault(v, None)
    return list(seen)


def match(x, table):
    """match(x, table): 1-based positions of the first match, 0 for none (R's NA)"""
    first = {}
    for i, v in enumerate(np.asarray(table, dtype=object).reshape(-1, order="F")):
        first.setdefault(v, i + 1)
    return np.array([first.get(v, 0) for v in np.asarray(x, dtype=object).reshape(-1, order="F")], dtype=np.int64)


def rep_len(x, n):
    """rep_len(x, length.out)"""
    a = np.asarray(x).reshape(-1)
    return np.resize(a, n) if a.size else a


def signif(x, digits):
    return float(f"{x:.{digits}g}")


def seqBy(frm, to, by):
    """seq(from, to, by) for doubles (seq.default): from + (0:n) * by, capped at to"""
    n = (to - frm) / by
    dd = abs(to - frm) / max(abs(to), abs(frm))
    if dd < 100 * np.finfo(float).eps:
        return np.array([float(frm)])
    n = int(n + 1e-10)
    x = frm + np.arange(n + 1) * by
    return np.minimum(x, to) if by > 0 else np.maximum(x, to)


def num(x):
    """as.double(x): a float if x has length 1, else a 1-D float array"""
    a = dbl(x)
    return float(a[0]) if a.size == 1 else a


_QUIET = [0]


def message(*args):
    """R's message(...): to stderr, unless inside suppressMessages()"""
    if not _QUIET[0]:
        import sys
        print(msg(*args), file=sys.stderr)


class suppressMessages:
    """with suppressMessages(): ... (R's suppressMessages())"""

    def __enter__(self):
        _QUIET[0] += 1

    def __exit__(self, *exc):
        _QUIET[0] -= 1


def isTRUE(x):
    """isTRUE(x): a single TRUE"""
    return isinstance(x, (bool, np.bool_)) and bool(x) or (isinstance(x, np.ndarray) and x.dtype == bool and x.size == 1 and bool(x.reshape(-1)[0]))
