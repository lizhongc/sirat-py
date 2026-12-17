"""loadDroplets.R: cells loaded into droplets (doublets, empty droplets, ambient RNA)."""

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import _rbase as rb
from ._rbase import stop
from ._rdata import RList
from ._rstats import rpois, sample, sample_int
from .moleculesFromCounts import _hasNames, _sparseFrame
from .utils import _checkNumber


def loadDroplets(molecules, cells_loaded=None, droplets=62500, ambient_fraction=0.05, barcodes=None, barcode_length=16, labels=None):
    r"""Load Cells into Droplets: Multiplets, Empties and Ambient Molecules.

    Builds the droplets \times transcripts matrix that simCells takes from a pool of cells by
    simulating the loading of a droplet run: each cell lands in a random droplet, so some droplets
    hold two or more cells (multiplets) and most hold none (empties); every droplet also receives
    ambient molecules; and each droplet draws its barcode, so that two droplets can share one. The
    truth table records, per barcode, the cells and the ambient molecules.

    Parameters
    ----------
    molecules
        the pool of cells: a cells \times transcripts matrix of molecules (dense or sparse) with
        cell ids as row names, for example from moleculesFromCounts.
    cells_loaded
        number of cells put into the droplets. Up to nrow(molecules) cells are drawn without
        replacement; more are drawn with replacement, so that cells recur.
    droplets
        number of droplets. The cells per droplet are Poisson with mean cells_loaded / droplets. The
        default, 62,500, gives the multiplet rate of the 10x Chromium loading table, about 0.8% per
        1,000 cells recovered.
    ambient_fraction
        expected share of ambient molecules among all molecules (0 to 0.99). The ambient molecules
        are ambient_fraction / (1 - ambient_fraction) times the molecules of the loaded cells,
        spread over the droplets (a Poisson count per droplet) and following the pooled profile of
        the pool; the count per droplet therefore grows with cells_loaded, as the free mRNA of a
        suspension grows with its cells. The default, 0.05, matches the fraction of reads in cells
        of real 10x runs; with 10,000 loaded cells of 5,000 molecules in 62,500 droplets it gives
        about 40 ambient molecules per droplet. 0 gives no ambient molecules and no empty droplets.
    barcodes
        None for distinct random barcodes of barcode_length bases, or a whitelist (character vector)
        from which every droplet draws its barcode at random, so that two droplets may share a
        barcode and their contents merge. Give the full whitelist of the protocol, not the barcodes
        of a count matrix, or collisions are far too frequent.
    barcode_length
        length of the random barcodes when barcodes = None: 16 (the default) for 10x, 12 for Drop-
        seq (quality_profile = "nextseq-dropseq" in simCells).
    labels
        optional cell labels (cell types), one per row of molecules or named by cell id, recorded in
        the truth table.

    Returns
    -------
    A list with molecules, a dgCMatrix with one row per barcode (its row names) and the transcripts
    of the pool as columns, and droplets, a data frame with one row per barcode: barcode, cells
    (number of cells), cell.ids (their ids, comma-separated), type ("singlet", "multiplet" or
    "empty"), ambient (ambient molecules), and with labels also labels and heterotypic.

    Details
    -------
    A droplet run cannot count cells before they are encapsulated: a droplet takes whatever cells
    are in its volume of suspension, so the cells per droplet are Poisson and multiplets come with
    the loading. With mean lambda cells per droplet, the multiplet fraction among occupied droplets
    is about lambda / 2, and the number of cells recovered about lambda times the droplets; the
    multiplet rate therefore rises in proportion to the cells recovered, which is the loading table
    of 10x Genomics, and the default droplets reproduces it. Triplets appear at about lambda^2 / 6.

    The molecules of a multiplet are the sum of its cells' molecules, as the UMI counts of doublets
    in real data show. Which cell types pair is decided by the composition of the pool, as in the
    run itself; with labels, the truth table says whether a multiplet is heterotypic.

    Ambient molecules are the free mRNA of the suspension, captured by every droplet; empty droplets
    then hold only ambient molecules, which is what the barcode-rank plot shows below its knee.
    Their profile is the pooled profile of the cells.

    Not simulated: cell aggregates (which make multiplets non-Poisson), unequal capture of the cells
    in one droplet, and an ambient profile biased towards damaged cell types.

    See Also
    --------
    simCells, moleculesFromCounts

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    if not isinstance(molecules, pd.DataFrame) or not _hasNames(molecules.index): raise stop("molecules must have cell ids as row names.")
    rown, coln = list(molecules.index), list(molecules.columns)
    if cells_loaded is None: cells_loaded = len(rown)
    if len(coln) and all(isinstance(t, pd.SparseDtype) for t in molecules.dtypes): mol = sp.csc_matrix(molecules.sparse.to_coo(), dtype=float)
    else: mol = sp.csc_matrix(molecules.to_numpy(dtype=float))
    mol.eliminate_zeros()
    if np.isnan(mol.data).any(): raise stop("molecules must have no missing values.")
    if np.any(mol.data < 0) or np.any(mol.data != np.round(mol.data)): raise stop("molecules must hold non-negative integer counts.")
    n = mol.shape[0]
    cells_loaded = _checkNumber(cells_loaded, "cells.loaded", 1, 1e8, integer=True)
    droplets = _checkNumber(droplets, "droplets", 1, 1e9, integer=True)
    ambient_fraction = _checkNumber(ambient_fraction, "ambient.fraction", 0, 0.99)
    barcode_length = _checkNumber(barcode_length, "barcode.length", 4, 32, integer=True)
    if barcodes is not None:
        barcodes = list(np.atleast_1d(barcodes))
        if not all(isinstance(b, str) and re.search(r"^[ACGT]+\Z", b) for b in barcodes) or len({len(b) for b in barcodes}) != 1: raise stop("barcodes must be a character vector of barcodes of one length (A, C, G, T).")
    if labels is not None:
        if isinstance(labels, dict): labels = pd.Series(labels, dtype=object)
        if isinstance(labels, pd.Series) and _hasNames(labels.index): labels = [labels.get(r) for r in rown]
        labels = list(labels)
        if len(labels) != n or any(l is None or (isinstance(l, float) and np.isnan(l)) for l in labels): raise stop("labels must give one label per cell of molecules (or be named by cell id).")
        labels = [rb.asCharacter(l) for l in labels]

    cell = sample_int(n, cells_loaded) if cells_loaded <= n else sample_int(n, cells_loaded, replace=True)
    drop = sample_int(droplets, cells_loaded, replace=True)

    prof = np.asarray(mol.sum(axis=0)).reshape(-1)
    rows = np.asarray(mol.sum(axis=1)).reshape(-1)
    expected = ambient_fraction / (1 - ambient_fraction) * rb.sum(rows[cell - 1])
    amb = rpois(droplets, expected / droplets).astype(np.int64) if expected > 0 else np.zeros(droplets, dtype=np.int64)

    used = np.unique(np.concatenate((drop, np.flatnonzero(amb > 0) + 1)))
    bc = _randomBarcodes(used.size, barcode_length) if barcodes is None else list(sample(np.array(barcodes, dtype=object), used.size, replace=True))
    bcOf = dict(zip(used.tolist(), bc))
    bcd = [bcOf[d] for d in drop.tolist()]
    ub = list(dict.fromkeys(bc))
    r = rb.match(bcd, ub)

    S = sp.csc_matrix((np.ones(cell.size), (r - 1, cell - 1)), shape=(len(ub), n))
    m = S @ mol
    A = int(amb.sum())
    if A > 0:
        tx = sample_int(mol.shape[1], A, replace=True, prob=prof)
        ra = rb.match([bcOf[u] for u in np.repeat(used, amb[used - 1]).tolist()], ub)
        m = m + sp.csc_matrix((np.ones(A), (ra - 1, tx - 1)), shape=m.shape)
    m = sp.csc_matrix(m)
    m.sort_indices()

    ids = [rown[c - 1] for c in cell]
    ncell = np.zeros(len(ub), dtype=np.int32)
    cellIds = [""] * len(ub)
    groups = {}
    for k, rr in enumerate(r.tolist()): groups.setdefault(rr, []).append(k)
    for rr, ks in groups.items():
        ncell[rr - 1] = len(ks)
        cellIds[rr - 1] = ",".join(ids[k] for k in ks)
    ambient = np.zeros(len(ub), dtype=np.int32)
    pos = {b: k for k, b in enumerate(ub)}
    for u, b in zip(used.tolist(), bc): ambient[pos[b]] += amb[u - 1]
    truth = pd.DataFrame({"barcode": ub, "cells": ncell, "cell.ids": cellIds, "type": np.where(ncell == 0, "empty", np.where(ncell == 1, "singlet", "multiplet")).astype(object), "ambient": ambient})
    if labels is not None:
        lab = [""] * len(ub)
        het = [None] * len(ub)
        for rr, ks in groups.items():
            ls = [labels[cell[k] - 1] for k in ks]
            lab[rr - 1] = ",".join(ls)
            het[rr - 1] = len(set(ls)) > 1
        truth["labels"] = lab
        truth["heterotypic"] = pd.Series(het, dtype=object)
    return RList(molecules=_sparseFrame(m, ub, coln), droplets=truth)


def _randomBarcodes(n, len_):
    if n > 4 ** len_: raise stop("barcode.length = ", len_, " gives ", 4 ** len_, " distinct barcodes, fewer than the ", n, " droplets in use; use longer barcodes or fewer droplets.")
    bc = []
    while len(bc) < n:
        new = ["".join(sample(np.array(["A", "C", "G", "T"], dtype=object), len_, True)) for _ in range(n - len(bc))]
        bc = list(dict.fromkeys(bc + new))
    return bc
