"""Golden tests run from the SIRAT-py root (cases use paths relative to it, as make_golden.R does).
They test the installed sirat (with its built _core), so the source tree is taken off sys.path."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:] = [p for p in sys.path if p not in ("", ".", str(ROOT))]
sys.path.insert(0, str(ROOT / "tests" / "golden"))
sys.path.insert(0, str(ROOT / "tests"))
os.chdir(ROOT)


import pytest


@pytest.fixture(autouse=True)
def _restore_case_registry():
    """registerCase() changes a package-wide registry (as in R); undo it after each test"""
    import importlib
    design = importlib.import_module("sirat.design")
    saved = dict(design._cases)
    yield
    design._cases.clear()
    design._cases.update(saved)
