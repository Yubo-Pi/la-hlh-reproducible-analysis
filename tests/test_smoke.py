"""Data-free smoke tests that run in CI without the protected source workbook."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lahhlh_repro import __version__
from lahhlh_repro.constants import CORE6
from lahhlh_repro.modeling import model_pipeline


def test_version_consistent():
    assert __version__ == "1.0.2"


def test_model_pipeline_fits_and_predicts_with_missing_values():
    rng = np.random.default_rng(2026)
    X = pd.DataFrame(rng.normal(size=(60, len(CORE6))), columns=list(CORE6))
    X.iloc[0:3, 2] = np.nan  # exercise training-only median imputation
    y = rng.integers(0, 2, size=60)
    fitted = model_pipeline(1.0, "l2").fit(X, y)
    probability = fitted.predict_proba(X)[:, 1]
    assert probability.shape == (60,)
    assert np.isfinite(probability).all()


def test_cli_help_works():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "run_all.py", "--help"],
        capture_output=True,
        text=True,
        cwd=root,
        timeout=60,
    )
    assert result.returncode == 0
    assert "--data" in result.stdout
    assert "--mode" in result.stdout
