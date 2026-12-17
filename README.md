# sirat (Python)

Python port of the R package [SIRAT](https://github.com/lizhongc/SIRAT). SIRAT simulates sequencing
data from a known truth. It writes either count matrices or gzipped FASTQ files, and it returns the
truth with them: which genes or transcripts change, by how much, and where every read came from. Use
it to test and compare analysis methods.

The C read engine of the R package is used as plain C, without the R API; the R code is ported line
by line, with R's random number generator. `sirat.set_seed(k)` starts the stream of R's `set.seed(k)`, so the same seed
and inputs give the same counts and the same FASTQ files as the R package.

## What it simulates

| Output | Functions | Data |
|---|---|---|
| Gene counts | `simAbundance()`, `simParams()`, `simCounts()` | bulk RNA-seq count matrix |
| Other counts | `simFrac()`, `simPairCounts()` | fractional counts; paired counts (e.g. two alleles per gene) |
| Transcript design | `makeBaseline()`, `makeDesign()`, `simTPM()`, `simFASTQ()` | differential transcript expression and usage, then FASTQ per sample |
| One bulk library | `simBulk()` | paired-end FASTQ from a transcript FASTA |
| Droplet single-cell | `moleculesFromCounts()`, `loadDroplets()`, `simCells()` | 10x Chromium 3' or Drop-seq FASTQ |
| Bulk ATAC-seq | `atacSampler()`, `simATAC()` | paired-end FASTQ from a genome FASTA and peaks |

Every simulation has three layers:

1. **Expected abundance and known effects.** A baseline (built-in or your own) with group, batch,
   differential expression or differential usage effects.
2. **Biological variation.** Gene-wise dispersions with an optional mean-dispersion trend and noisy
   samples (`simParams()`).
3. **Output.** Counts, or reads through a library and sequencer model: fragment length and coverage
   bias, PCR duplicates and UMIs, Illumina quality profiles with sequencing errors, adapter
   read-through, adapter dimers, optical duplicates and Illumina read names.

## From R to Python

Functions keep their R names. Arguments are R's with `_` for `.` (`library.size` becomes
`library_size`). R lists are dicts whose elements can also be read as attributes (`x.counts`), with
`_` for `.` in their names; R data frames are pandas DataFrames that keep R's column names; matrices
with row and column names are DataFrames (sparse ones have sparse columns); factors are pandas
Categoricals; `NULL` is `None`. Errors are `ValueError`s with R's messages, and R's warnings are
`sirat.SiratWarning`s. `help(sirat.simBulk)` shows the text of the R help page.

## Installation

```sh
pip install sirat
```

It needs Python 3.13 or later, NumPy 2, SciPy, pandas 3 and platformdirs. A wheel is provided for CPython 3.13 on
Linux x86_64; elsewhere pip builds from source, which needs a C compiler with OpenMP, zlib, meson-python and
NumPy 2. It supports Linux and macOS (not Windows). The built-in salmon quantifications used by `makeBaseline()` are
downloaded on first use from `data-raw/baselines` of the R repository and cached.

## Quick start

### Gene counts

```python
import numpy as np
import sirat

sirat.set_seed(1)
group = ["A", "A", "A", "B", "B", "B"]
a = sirat.simAbundance(group, ngenes=2000, de=dict(prop=0.1, lfc=2))
x = sirat.simCounts(a, library_size=2e7)
x.counts.shape                           # 2000 genes x 6 samples
np.unique(a.deVsFirst, return_counts=True)   # the truth: which genes are differentially expressed
```

### Reads from one bulk library

```python
import os, tempfile
from importlib.resources import files

fa = str(files("sirat") / "extdata" / "toy-transcripts.fa")
out = os.path.join(tempfile.mkdtemp(), "s1")
res = sirat.simBulk(fa, expression_levels=[1, 2, 3], output_prefix=out,
                    library_size=1e4, truth_in_read_names=True)
res                                          # read pairs per transcript
sorted(os.listdir(os.path.dirname(out)))     # s1_R1.fastq.gz, s1_R2.fastq.gz
```

Add `duplication_rate` for PCR duplicates, `umi_length` for UMIs, `optical_duplication_rate`,
`adapter_dimer_rate` and `read_names="illumina"` for the other artefacts.

### A transcript-level experiment

```python
b = sirat.makeBaseline(assembly="hg38")      # downloads a built-in quantification once
tp = sirat.simTPM(b, group=["A"] * 3 + ["B"] * 3, library_size=3e7)
sirat.simFASTQ(tp, transcript_file="gencode.v50.transcripts.fa.gz",
               output_dir="sim", nthreads=8)
```

`simFASTQ()` writes the FASTQ files of each sample to `output_dir`, with a targets table, the true
transcript counts and the design.

### Droplet single-cell

```python
import pandas as pd

tx = list(sirat.scanFasta(fa)["TranscriptID"])
rng = np.random.default_rng(1)
bcs = ["".join(rng.choice(list("ACGT"), 16)) for _ in range(20)]
m = pd.DataFrame(rng.poisson(5, (20, len(tx))), index=bcs, columns=tx)
res = sirat.simCells(fa, m, os.path.join(tempfile.mkdtemp(), "cells"), library_size=5000)
res.cells.head()
```

See `help(sirat.simATAC)` for ATAC-seq.

## Reproducibility and speed

- Call `sirat.set_seed()` before a simulation; the same seed and inputs give the same files, in
  Python and in R. NumPy's own generators (as in the example above) are separate from it.
- The read engine is written in C with OpenMP. Use `nthreads` to run in parallel; the output does
  not depend on the number of threads.
- Memory stays bounded whatever the library size: reads are simulated and written in chunks.

## Source layout

| Folder | Contents |
|---|---|
| `sirat/` | the Python package: the R functions ported line by line |
| `csrc/core/` | the read engine: the R package's C code (`src/`) with `calloc`/`free` instead of R's allocator; `UPSTREAM.md` says which R files it came from, and `data-raw/check-core-upstream.sh` lists those changed since |
| `csrc/rmath/` | R's computational code in plain C: R 4.6.1's `nmath` (`nmath/`), random number generator and `sample()` (`rng.c`), and arithmetic where NumPy differs from R (`arith.c`); `rmathlib.h` is its header |
| `csrc/python/` | the CPython module `sirat._core`, which connects the two to Python |

## Tests

`python -m pytest tests` runs the ported tests of the R package and the golden tests, which compare
the values and output files of every function with those of the R package (see
`tests/golden/make_golden.R` to regenerate them).

## License

GPL-3 (GNU General Public License, version 3 only; see `LICENSE`). `csrc/rmath` holds code from R 4.6.1: its `nmath` library and its random number generator and arithmetic rules (GPL-2 or later). `COPYRIGHTS` lists the authors and sources of the bundled code and data.
