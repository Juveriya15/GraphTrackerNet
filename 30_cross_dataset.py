"""
Step 30 - cross-dataset generalisation and robustness strategies (reviewer 1.7).

  (a) zero-shot transfer: every main-experiment model trained on one dataset
      is evaluated on the TEST patients of the other dataset (no fine-tuning)
  (b) intensity/contrast/bias-field augmentation: GraphTrackerNet retrained
      with strong augmentation, evaluated in-domain and cross-domain
  (c) few-shot fine-tuning: the main GraphTrackerNet runs are fine-tuned on
      C.FEW_SHOT_PATIENTS training patients of the target dataset

Usage: python 30_cross_dataset.py [--seeds ...] [--skip-aug] [--skip-fewshot]
Output: outputs/tables/table_cross_dataset.csv/.tex, outputs/results/cross_per_seed.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import config as C
from gtn.data import load_splits
from gtn.engine import evaluate_run, metrics, run_path, train_run, tuned_hparams
from gtn.registry import ALL_MODELS, LABELS, PROPOSED
from gtn.tables import fmt_mean_sd, write_table
from gtn.utils import banner

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="*", type=int, default=C.SEEDS)
ap.add_argument("--models", nargs="*", default=ALL_MODELS)
ap.add_argument("--skip-aug", action="store_true")
ap.add_argument("--skip-fewshot", action="store_true")
args = ap.parse_args()

pairs = [(a, b) for a in C.MAIN_DATASETS for b in C.MAIN_DATASETS if a != b]
rows = []

# (a) zero-shot ---------------------------------------------------------------
for src, dst in pairs:
    for m in args.models:
        for seed in args.seeds:
            rd = run_path("main", src, m, seed)
            if not (rd / "best.pt").exists():
                print(f"  [missing] {rd} - run 11_train_main.py first")
                continue
            for test in (src, dst):
                rows.append({"setting": "zero-shot", "model": m, "train": src, "test": test, "seed": seed,
                             **metrics(evaluate_run(rd, test))})

# (b) strong augmentation -----------------------------------------------------
if not args.skip_aug:
    for src, dst in pairs:
        hp = tuned_hparams(PROPOSED, src)
        for seed in args.seeds:
            banner(f"CROSS | strong augmentation | train {src} | seed {seed}")
            rd = run_path("cross_aug", src, PROPOSED, seed)
            train_run(rd, PROPOSED, src, seed, augment="strong", **hp)
            for test in (src, dst):
                rows.append({"setting": "strong augmentation", "model": PROPOSED, "train": src, "test": test,
                             "seed": seed, **metrics(evaluate_run(rd, test))})

# (c) few-shot fine-tuning ----------------------------------------------------
if not args.skip_fewshot:
    for src, dst in pairs:
        for seed in args.seeds:
            shots = load_splits(dst, seed)["few_shot"]
            init = run_path("main", src, PROPOSED, seed) / "best.pt"
            if not init.exists():
                continue
            banner(f"CROSS | few-shot ({len(shots)} patients) | {src} -> {dst} | seed {seed}")
            rd = run_path("cross_fewshot", f"{src}_to_{dst}", PROPOSED, seed)
            train_run(rd, PROPOSED, dst, seed, train_pids=shots, init_from=init, lr=1e-4,
                      epochs=max(2, C.EPOCHS // 2))
            rows.append({"setting": f"few-shot ({len(shots)} patients)", "model": PROPOSED, "train": src,
                         "test": dst, "seed": seed, **metrics(evaluate_run(rd, dst))})

per = pd.DataFrame(rows)
per.to_csv(C.RESULTS_DIR / "cross_per_seed.csv", index=False)

out = []
for (setting, m, tr, te), d in per.groupby(["setting", "model", "train", "test"], sort=False):
    out.append({"Setting": setting, "Model": LABELS.get(m, m), "Train": tr, "Test": te,
                "MEE (mm)": fmt_mean_sd(d.MEE_mm), "MEE (norm.)": fmt_mean_sd(d.MEE, 4),
                "P95 (mm)": fmt_mean_sd(d.p95_mm)})
if out:
    write_table(pd.DataFrame(out), "table_cross_dataset",
                "In-domain and cross-dataset localisation error, with two robustness strategies.",
                "tab:cross", "Test = test patients of the named dataset, tumour frames only. Mean ± SD over seeds.")
