"""
Step 11 - main experiment: every model x every dataset x 5 seeds
(reviewers 1.5, 1.6, 1.8).

Models: CNN, ResNet18, SwinUNETR, nnUNet (image baselines) and the four
GraphTrackerNet variants A_GNN, B_CA, C_NW, D_Full (Table 2).
Each run is trained on the dataset's train patients, selected on its val
patients and evaluated on its test patients (tumour frames only).
Graph models are also evaluated with an "oracle" anchor (graph centred on the
ground truth) as a reference that reproduces the submitted protocol.

Runs that already finished are skipped, so the script can be restarted.

Usage: python 11_train_main.py [--datasets ...] [--models ...] [--seeds 0 1 2 3 4]
Output: outputs/results/runs/main/<dataset>/<model>/seed<k>/{best.pt, history.csv, run.json, pred_*.csv.gz}
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C
from gtn.engine import evaluate_run, metrics, run_path, train_run, tuned_hparams
from gtn.registry import ALL_MODELS, GRAPH_MODELS
from gtn.utils import banner

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="*", default=C.MAIN_DATASETS)
ap.add_argument("--models", nargs="*", default=ALL_MODELS)
ap.add_argument("--seeds", nargs="*", type=int, default=C.SEEDS)
args = ap.parse_args()

for ds in args.datasets:
    for m in args.models:
        hp = tuned_hparams(m, ds)
        for seed in args.seeds:
            banner(f"MAIN | {ds} | {m} | seed {seed} | {hp or 'default hyper-parameters'}")
            rd = run_path("main", ds, m, seed)
            train_run(rd, m, ds, seed, **hp)
            df = evaluate_run(rd, ds)
            res = metrics(df)
            print(f"  test: MEE {res.get('MEE', float('nan')):.4f} | MEE {res.get('MEE_mm', float('nan')):.2f} mm "
                  f"| {res.get('n_frames', 0)} frames, {res.get('n_patients', 0)} patients")
            if m in GRAPH_MODELS:
                evaluate_run(rd, ds, tag="_oracle", anchor_mode="oracle")
