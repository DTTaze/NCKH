"""
Unified frame-level anomaly benchmark package (`src.benchmark`).

Provides shared data loading, provenance & protocol validation,
anomaly map pooling & scoring, normal-validation calibration,
video-cluster bootstrap metrics, and multi-model comparison utilities.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


def ensure_single_openmp_runtime() -> str | None:
    """
    On Windows Conda environments where both Conda MKL (`Library/bin/libiomp5md.dll`)
    and PyTorch (`torch/lib/libiomp5md.dll`) exist, preloads the Conda OpenMP runtime
    into the process table before PyTorch adds its DLL directory so Windows reuses
    a single OpenMP runtime instance without setting `KMP_DUPLICATE_LIB_OK=TRUE`.
    """
    if os.name != "nt":
        return None
    conda_lib_bin = Path(sys.prefix) / "Library" / "bin"
    conda_omp = conda_lib_bin / "libiomp5md.dll"
    if conda_omp.is_file():
        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        if str(conda_lib_bin) not in path_entries:
            os.environ["PATH"] = str(conda_lib_bin) + os.pathsep + os.environ.get("PATH", "")
        try:
            ctypes.CDLL(str(conda_omp))
            return str(conda_omp)
        except OSError:
            return None
    return None


PRELOADED_OPENMP_PATH = ensure_single_openmp_runtime()

PRIMARY_ANOMALY_MODELS = (
    "PaDiM",
    "PatchCore",
    "EfficientAD",
    "Reverse_Distillation",
)

CV_BASELINE_MODELS = (
    "CV_Reference",
    "CV_Gradient",
    "CV_DoG",
)

MODEL_KEY_TO_FOLDER = {
    "PaDiM": "padim",
    "PatchCore": "patchcore",
    "EfficientAD": "efficientad",
    "Reverse_Distillation": "reverse_distillation",
}

FOLDER_TO_MODEL_KEY = {v: k for k, v in MODEL_KEY_TO_FOLDER.items()}
