"""SIRAT: simulation of sequencing data as counts and FASTQ files (Python port of the R package).

Functions keep the R names (simCounts, makeBaseline, ...); arguments are R's with "." replaced by
"_" (library.size -> library_size). set_seed(k) gives the random numbers of R's set.seed(k).
"""

from ._rbase import SiratWarning
from ._rstats import set_seed
from .backgroundSequences import backgroundSequences
from .baselineTx import makeBaseline
from .design import _registerBuiltins, caseNames, makeDesign, registerCase
from .loadDroplets import loadDroplets
from .moleculesFromCounts import moleculesFromCounts
from .params import simParams
from .qualityProfile import estimateQualityProfile, getQualityProfile
from .scanFasta import scanFasta
from .simBulk import simBulk
from .simAbundance import simAbundance
from .simATAC import atacSampler, simATAC
from .simCells import simCells
from .simCounts import simCounts, simFrac
from .simPairCounts import simPairCounts
from .simulate import simFASTQ, simTPM

_registerBuiltins()

__all__ = ["set_seed", "SiratWarning", "simAbundance", "makeBaseline", "makeDesign", "registerCase", "caseNames", "simParams", "simCounts", "simFrac", "simPairCounts", "simTPM", "simFASTQ", "simBulk", "scanFasta", "estimateQualityProfile", "getQualityProfile", "backgroundSequences", "simCells", "moleculesFromCounts", "loadDroplets", "simATAC", "atacSampler"]
__version__ = "0.1.0"
