"""
Step 32 - external validation and cross-sequence evaluation (reviewer 1.4).

Applies every main-experiment model trained on a dataset's "source"
(set in 31_prepare_external.py) to each registered external or
cross-sequence dataset, on its test patients, without fine-tuning.

Output: outputs/tables/table_external.csv/.tex, outputs/results/external_per_seed.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import config as C
from gtn.engine import evaluate_run, metrics, run_path
from gtn.registry import ALL_MODELS, LABELS
from gtn.tables import fmt_mean_sd, write_table

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="*", type=int, default=C.SEEDS)
ap.add_argument("--models", nargs="*", default=ALL_MODELS)
args = ap.parse_args()

ext = {k: v for k, v in C.load_datasets().items() if v.get("role") in ("external", "cross_sequence")}
if not ext:
    sys.exit("No external datasets registered: run 31_prepare_external.py (and 01, 02) first.")
rows = []
for name, info in ext.items():
    src = info["source"]
    for m in args.models:
        for seed in args.seeds:
            rd = run_path("main", src, m, seed)
            if not (rd / "best.pt").exists():
                continue
            rows.append({"dataset": name, "role": info["role"], "model": m, "train": src, "seed": seed,
                         **metrics(evaluate_run(rd, name))})
            rows.append({"dataset": src + " (in-domain)", "role": "reference", "model": m, "train": src,
                         "seed": seed, **metrics(evaluate_run(rd, src))})
per = pd.DataFrame(rows).drop_duplicates(subset=["dataset", "model", "seed"])
per.to_csv(C.RESULTS_DIR / "external_per_seed.csv", index=False)
out = []
for (ds, m), d in per.groupby(["dataset", "model"], sort=False):
    out.append({"Test data": ds, "Model": LABELS[m], "Patients": int(d.n_patients.iloc[0]),
                "MEE (mm)": fmt_mean_sd(d.MEE_mm), "P95 (mm)": fmt_mean_sd(d.p95_mm)})
write_table(pd.DataFrame(out), "table_external", "External and cross-sequence validation without fine-tuning.",
            "tab:external", "Models trained on the source dataset only. Mean ± SD over seeds.")
