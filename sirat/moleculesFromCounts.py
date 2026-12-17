"""moleculesFromCounts.R: gene-level counts of cells to transcript-level molecules for simCells()."""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._rbase import stop
from .utils import _nonzero


def _hasNames(index):
    return not isinstance(index, pd.RangeIndex)


def _sparseFrame(m, index, columns):
    """a DataFrame with sparse columns: the Python form of a dgCMatrix with dimnames"""
    return pd.DataFrame.sparse.from_spmatrix(sp.csc_matrix(m), index=list(index), columns=list(columns))


def moleculesFromCounts(counts, tx2gene, canonical=None):
    r"""Molecules per Cell and Transcript from a Count Matrix.

    Builds the cells \times transcripts matrix of captured molecules that simCells takes from a
    cells \times genes count matrix, as a counting pipeline returns it, by placing each gene's
    molecules on one of its transcripts.

    Parameters
    ----------
    counts
        matrix (dense or sparse, of any class of the Matrix package) of UMI counts, one row per cell
        with the cell barcode as row name and one column per gene with the gene id as column name.
    tx2gene
        character vector of gene ids named by transcript ids, covering the transcripts of the FASTA
        file that will be simulated from.
    canonical
        optional character vector of transcript ids, one per gene (for example the transcripts
        tagged Ensembl_canonical in a GENCODE or Ensembl GTF); a gene's molecules go to its
        canonical transcript when it is in tx2gene, otherwise to the first transcript of the gene in
        tx2gene.

    Returns
    -------
    A dgCMatrix with the cells as rows and the chosen transcripts as columns, in the order of the
    genes of counts.

    Details
    -------
    Droplet reads sit within a few hundred bases of the transcript's 3' end, so which isoform
    carries a gene's molecules matters only through where that isoform ends; isoforms that share a
    3' end give the same reads. The canonical transcript is the recommended choice: the longest
    isoform tends to have the longest 3' UTR, whose annotated end often lies beyond the poly(A) site
    in use. Genes with several poly(A) sites in use can be given several columns by building the
    matrix by hand.

    See Also
    --------
    simCells

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    if not isinstance(counts, pd.DataFrame) or not _hasNames(counts.index): raise stop("counts must have cell barcodes as row names and gene ids as column names.")
    if isinstance(tx2gene, dict): tx2gene = pd.Series(tx2gene, dtype=object)
    if not isinstance(tx2gene, pd.Series) or not all(isinstance(v, str) for v in tx2gene): raise stop("tx2gene must be a character vector of gene ids named by transcript ids.")
    if canonical is not None and not all(isinstance(v, str) for v in np.atleast_1d(canonical)): raise stop("canonical must be a character vector of transcript ids.")
    nz = _nonzero(counts, "counts")
    if np.any(nz["x"] < 0) or np.any(nz["x"] != np.round(nz["x"])): raise stop("counts must be non-negative integers.")
    tx = list(tx2gene.index)
    gid = list(tx2gene)
    first = {}
    for t, g in zip(tx, gid): first.setdefault(g, t)
    if canonical is not None:
        txpos = {}
        for k, t in enumerate(tx): txpos.setdefault(t, k)
        canonical = [c for c in np.atleast_1d(canonical) if c in txpos]
        for c in canonical: first[gid[txpos[c]]] = c
    gene = list(counts.columns)
    chosen = [first.get(g) for g in gene]
    na = [k for k, c in enumerate(chosen) if c is None]
    if na: raise stop(len(na), " genes of counts are not in tx2gene (first: ", gene[na[0]], ").")
    m = sp.csc_matrix((nz["x"], (nz["i"] - 1, nz["j"] - 1)), shape=counts.shape)
    return _sparseFrame(m, counts.index, chosen)
