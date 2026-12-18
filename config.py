"""
Central configuration for the GraphTrackerNet revision experiments.

Every script imports this file, so changing a value here changes it everywhere.
Paths and a few settings can also be overridden with environment variables,
which is how the smoke test runs the whole pipeline on synthetic data:

    GTN_DATA_ROOT   folder holding <pid>_img_proc.mha / <pid>_mask_proc.mha
    GTN_WORK_ROOT   folder where cache/, splits/, results/, figures/, tables/ go
    GTN_IMG_SIZE    side length that every frame is resized to (default 256)
    GTN_QUICK=1     tiny run (2 epochs, 1 seed, few patients) to check the code
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------

CODE_ROOT = Path(__file__).resolve().parent
def _data_root() -> Path:
    """GTN_DATA_ROOT if set; otherwise Datasets/processed_labelled_dataset next to
    the current folder or next to this code folder, so it does not matter where
    the scripts are started from."""
    if os.environ.get("GTN_DATA_ROOT"):
        return Path(os.environ["GTN_DATA_ROOT"]).expanduser().resolve()
    rel = Path("Datasets/processed_labelled_dataset")
    for base in (Path.cwd(), CODE_ROOT, CODE_ROOT.parent):
        if (base / rel).is_dir():
            return (base / rel).resolve()
    return (Path.cwd() / rel).resolve()


DATA_ROOT = _data_root()
WORK_ROOT = Path(os.environ.get("GTN_WORK_ROOT", str(CODE_ROOT / "outputs")))

CACHE_DIR = WORK_ROOT / "cache"
SPLITS_DIR = WORK_ROOT / "splits"
RESULTS_DIR = WORK_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
FIG_DIR = WORK_ROOT / "figures"
TABLE_DIR = WORK_ROOT / "tables"
DATASETS_JSON = WORK_ROOT / "datasets.json"

QUICK = os.environ.get("GTN_QUICK", "0") == "1"

# ----------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------
# "temporal": True  -> consecutive frames are time points (cine-MRI), so the
#                      forecasting head is trained and reported.
# "temporal": False -> consecutive frames are slices of a 3D volume, so the
#                      forecasting head is switched off (lambda = 0) and only
#                      localisation is reported.
# "split_from": name -> use the test patients of another dataset (for example a
#                      different MRI sequence of the same BraTS patients).
# "role": "external" -> never trained on; every patient is a test patient.

DEFAULT_DATASETS = {
    "TRACKRAD": {
        "root": str(DATA_ROOT),
        "pattern": "[A-Z]_*_img_proc.mha",   # TrackRAD ids: centre letter + number (A_001, B_002, ...)
        "temporal": True,
        "role": "main",
        "label": "TrackRAD2025 (cine-MRI)",
    },
    "BraTS": {
        "root": str(DATA_ROOT),
        "pattern": "BraTS20_Training_*_img_proc.mha",
        "temporal": False,
        "role": "main",
        "label": "BraTS2020 (FLAIR)",
    },
}


def load_datasets() -> dict:
    """Default datasets plus any external ones registered by 31_prepare_external.py."""
    ds = {k: dict(v) for k, v in DEFAULT_DATASETS.items()}
    if DATASETS_JSON.exists():
        ds.update(json.loads(DATASETS_JSON.read_text()))
    return ds


def register_dataset(name: str, entry: dict) -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    extra = json.loads(DATASETS_JSON.read_text()) if DATASETS_JSON.exists() else {}
    extra[name] = entry
    DATASETS_JSON.write_text(json.dumps(extra, indent=2))


MAIN_DATASETS = ["TRACKRAD", "BraTS"]

# ----------------------------------------------------------------------------
# Pre-processing
# ----------------------------------------------------------------------------

IMG_SIZE = int(os.environ.get("GTN_IMG_SIZE", "256"))   # frames resized to IMG_SIZE x IMG_SIZE
FEAT_GRID = 16                                           # encoder output is 128 x 16 x 16
FEAT_DIM = 128
INTENSITY_PERCENTILES = (0.5, 99.5)                      # per-patient clipping before [0, 1] scaling
MIN_TUMOUR_PIXELS = 10                                   # frames with fewer mask pixels count as empty
KEEP_EMPTY_FRAMES_STATIC = False                         # drop tumour-free slices of 3D volumes from the cache

# ----------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------

SPLIT_SEED = 42
SPLIT_FRACTIONS = (0.7, 0.1, 0.2)        # train / val / test, at PATIENT level
MIN_VALID_FRAMES = 2                     # patients with fewer tumour frames are excluded
FEW_SHOT_PATIENTS = 5                    # target-domain patients for few-shot fine-tuning

# Small datasets are evaluated by patient-level K-fold cross-validation instead
# of one 70/10/20 split, so that every patient is a test patient exactly once.
# Run with seed s uses fold s % K: with SEEDS 0..4 and K = 5 the five training
# runs of a model cover the five folds. TrackRAD2025 has 25 labelled
# centre-A patients, so a single split would leave only about 5 test patients.
CV_FOLDS = {"TRACKRAD": int(os.environ.get("GTN_CV_FOLDS", "5"))}
CV_VAL_PATIENTS = 2                      # validation patients taken from the training part of each fold


def is_cv(ds_name: str) -> bool:
    return CV_FOLDS.get(ds_name, 0) > 1

# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

SEEDS = [0, 1, 2, 3, 4]
ABLATION_SEEDS = [0, 1, 2]
BATCH_SIZE = 32
EPOCHS = 50
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 10                            # early stopping on validation loss
LAMBDA_FORECAST = 1.0                    # Eq. 6 (temporal datasets only)
ALPHA_COARSE = 1.0                       # weight of the coarse (anchor) localisation loss
BETA_RADIUS = 0.1                        # weight of the radius loss
TEACHER_FORCING_P = 0.5                  # prob. of using a jittered GT anchor during training
ANCHOR_JITTER = 0.03                     # std of that jitter, in normalised image units
NUM_WORKERS = int(os.environ.get("GTN_WORKERS", "4"))

# Learning-rate / batch grid searched for EVERY model on the validation set (reviewer 1.5)
TUNE_LRS = [1e-3, 5e-4, 1e-4]
TUNE_BATCH = [16, 32]

# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------

BOOTSTRAP_N = 2000
CI_LEVEL = 0.95

# ----------------------------------------------------------------------------
# Quick mode (smoke test only, never for paper numbers)
# ----------------------------------------------------------------------------

if QUICK:
    SEEDS = [0]
    ABLATION_SEEDS = [0]
    EPOCHS = 2
    PATIENCE = 2
    BATCH_SIZE = 8
    TUNE_LRS = [1e-3]
    TUNE_BATCH = [8]
    BOOTSTRAP_N = 200
    NUM_WORKERS = 0
