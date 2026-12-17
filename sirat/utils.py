"""utils.R: argument checks and small helpers."""

import gzip
import os
import tempfile

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import _rbase as rb
from ._rbase import stop


def _checkFile(x, what):
    if not isinstance(x, str): raise stop(what, " must be a single file name.")
    if not os.path.exists(os.path.expanduser(x)): raise stop(what, " does not exist: ", x)
    return os.path.realpath(os.path.expanduser(x))


def _checkNumber(x, what, lo, hi, integer=False):
    v = float(np.asarray(x).reshape(-1)[0]) if rb.isNumeric(x) and rb.length(x) == 1 else None
    if v is None or not np.isfinite(v) or v < lo or v > hi or (integer and v != round(v)): raise stop(what, " must be an integer from " if integer else " must be a single number from ", lo, " to ", hi, ".")
    return int(v) if integer else v


def _bucketDir():
    try:
        d = tempfile.mkdtemp(prefix=f"siratbk{os.getpid()}_")
    except OSError:
        raise stop("cannot create a temporary directory in ", tempfile.gettempdir(), ".") from None
    return os.path.realpath(d)


def _checkFlag(x, what):
    if not isinstance(x, (bool, np.bool_)): raise stop(what, " must be TRUE or FALSE.")
    return bool(x)


def _checkPrefix(x):
    if not isinstance(x, str): raise stop("output.prefix must be a single character string.")
    if x.endswith("/") or x.endswith("\\"): raise stop("output.prefix must end with the start of the file names, not with a directory separator.")
    d = os.path.dirname(x) or "."
    if not os.path.isdir(os.path.expanduser(d)): raise stop("The directory of output.prefix does not exist: ", d)
    d = os.path.expanduser(d)
    return os.path.join(os.path.realpath(d), os.path.basename(x))


def _pcrBeta(eta, sd, what):
    if sd == 0: return np.array([0.0, 0.0])
    if rb.rpow(sd, 2) >= eta * (1 - eta): raise stop(what, " must be smaller than sqrt(pcr.efficiency * (1 - pcr.efficiency)) = ", rb.signif(rb.sqrt(eta * (1 - eta)), 3), ".")
    k = eta * (1 - eta) / rb.rpow(sd, 2) - 1
    return np.array([eta * k, (1 - eta) * k])


def _nonzero(x, what):
    """i, j (1-based, column-major order) and x of the non-zero entries; x may also be a DataFrame
    (dense, or with sparse columns), the Python form of a matrix with dimnames"""
    if isinstance(x, pd.DataFrame):
        x = x.sparse.to_coo() if len(x.columns) and all(isinstance(t, pd.SparseDtype) for t in x.dtypes) else x.to_numpy(dtype=float)
    if sp.issparse(x):
        x = sp.csc_matrix(x, dtype=float)
        x.sort_indices()
        if np.isnan(x.data).any(): raise stop(what, " must have no missing values.")
        return dict(i=x.indices.astype(np.int64) + 1, j=np.repeat(np.arange(1, x.shape[1] + 1), np.diff(x.indptr)), x=x.data.copy())
    x = np.asarray(x, dtype=float)
    if np.isnan(x).any(): raise stop(what, " must have no missing values.")
    k = np.flatnonzero(x.reshape(-1, order="F") != 0) + 1
    return dict(i=(k - 1) % x.shape[0] + 1, j=(k - 1) // x.shape[0] + 1, x=x.reshape(-1, order="F")[k - 1])


def _openText(path):
    """file(path) / gzfile(path) for reading text: gzip or plain, by the file's first bytes"""
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt", newline=None) if gz else open(path, "r", newline=None)
