"""An independent, correctness-first CPU benchmark of DOCC."""

from pathlib import Path

__version__ = "1.0.0"

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "data" / "cache"
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
BUILD_DIR = REPO_ROOT / "build"
RESULTS_DIR = REPO_ROOT / "results"
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "docc_codegen"
FIGURES_DIR = REPO_ROOT / "figures"
