"""Run each research suite in its own Python process to isolate top-level imports."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("suite", ["research/ov_nextgen", "research/ov_pilot", "research/ov_ts", "ov_strategy"])
def test_research_suite(suite):
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-m", "unittest", "discover"], cwd=root / suite,
                   env={**os.environ, "OV_ROOT":str(root), "OMP_NUM_THREADS":"2"}, check=True)
