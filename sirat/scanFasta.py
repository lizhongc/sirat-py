"""scanFasta.R: the sequences of a FASTA file."""

import numpy as np
import pandas as pd

from . import _core
from . import _rbase as rb
from .utils import _checkFile, _checkFlag


def scanFasta(transcript_file, simplify_transcript_names=False):
    """Summarise the Sequences in a FASTA File.

    scanFasta returns the names and lengths of the sequences in a FASTA or gzipped FASTA file, and
    flags sequences that repeat an earlier one.

    Parameters
    ----------
    transcript_file
        character string giving the name of a FASTA or gzipped FASTA file.
    simplify_transcript_names
        logical; if True, names are cut at the first space, tab or |. Trailing spaces and tabs are
        always removed from names, and a header starting with # is an ordinary record.

    Returns
    -------
    A data frame with one row per sequence and columns

      TranscriptID  character  sequence name
      Length        integer    sequence length
      Occurrence    integer    number of sequences in the file identical to this one, including itself
      Duplicated    logical    is the sequence a repeat of an earlier one?

    Selecting rows with Duplicated == False keeps one copy of every distinct sequence.

    Details
    -------
    Sequences are read as by simBulk (upper case, U as T, other letters than A, C, G, T, N as N,
    characters that are not letters dropped) before they are compared, so sequences that differ only
    in case are duplicates. Carriage returns, blank lines and a missing final newline are accepted,
    and lines may have any length. simBulk uses the same reader. A message reports the number of
    repeated sequences; suppressMessages silences it.

    See Also
    --------
    simBulk

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    transcript_file = _checkFile(transcript_file, "transcript.file")
    _checkFlag(simplify_transcript_names, "simplify.transcript.names")
    s = _core.C_scanFasta(transcript_file, simplify_transcript_names)
    first = np.asarray(s["first"]).reshape(-1)
    u, cnt = np.unique(first, return_counts=True)
    occ = cnt[np.searchsorted(u, first)].astype(np.int32)
    dup = first != np.arange(1, first.size + 1)
    if dup.any(): rb.message(int(dup.sum()), " sequences are repeats of earlier sequences; see the Duplicated column.")
    return pd.DataFrame({"TranscriptID": list(s["name"]), "Length": np.asarray(s["length"]).reshape(-1), "Occurrence": occ, "Duplicated": dup})
