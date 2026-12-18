"""
Step 10 (recommended) - tune learning rate and batch size on the VALIDATION
set for every model, including the baselines (reviewer 1.5: "optimised fairly").

Grid: C.TUNE_LRS x C.TUNE_BATCH, seed 0. The best setting per model and
dataset is saved to outputs/results/tuning/<dataset>/<model>.json and used
automatically by 11_train_main.py. If this step is skipped, every model is
trained with the same default settings (lr 1e-3, batch 32).

Usage: python 10_tune_hyperparameters.py [--datasets ...] [--models ...]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import config as C
from gtn.engine import tune
from gtn.registry import ALL_MODELS
from gtn.tables import write_table
from gtn.utils import banner

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="*", default=C.MAIN_DATASETS)
ap.add_argument("--models", nargs="*", default=ALL_MODELS)
args = ap.parse_args()

rows = []
for ds in args.datasets:
    for m in args.models:
        banner(f"Tuning {m} on {ds}")
        best = tune(m, ds)
        rows.append({"Dataset": ds, "Model": m, "LR": best["lr"], "Batch": best["batch_size"],
                     "Val MEE": round(best["val_mee"], 4)})
write_table(pd.DataFrame(rows), "tableS_tuning", "Hyper-parameters selected on the validation set for every model.",
            "tab:tuning")
