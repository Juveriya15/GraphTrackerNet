"""
Step 40 - node masking analysis (interpretability, kept from the submission
but now run on test patients only and with each model's own settings).

Tumour-node or context-node features are set to zero at inference.

Output: outputs/tables/table_node_masking.csv/.tex, outputs/figures/node_masking.png/.pdf
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from gtn.engine import evaluate_run, metrics, run_path
from gtn.plotting import PALETTE, savefig
from gtn.registry import GRAPH_MODELS, LABELS
from gtn.tables import fmt_mean_sd, write_table

rows = []
for ds in C.MAIN_DATASETS:
    for m in GRAPH_MODELS:
        for seed in C.SEEDS:
            rd = run_path("main", ds, m, seed)
            if not (rd / "best.pt").exists():
                continue
            for cond, mask in [("none", None), ("tumour nodes masked", "tumour"), ("context nodes masked", "context")]:
                tag = "" if mask is None else f"_mask{mask}"
                rows.append({"dataset": ds, "model": m, "seed": seed, "condition": cond,
                             **metrics(evaluate_run(rd, ds, tag=tag, mask_nodes=mask))})
per = pd.DataFrame(rows)
if per.empty:
    sys.exit("No main runs found.")
per.to_csv(C.RESULTS_DIR / "node_masking_per_seed.csv", index=False)
out = []
for (ds, m, cond), d in per.groupby(["dataset", "model", "condition"], sort=False):
    out.append({"Dataset": ds, "Model": LABELS[m], "Condition": cond, "MEE (mm)": fmt_mean_sd(d.MEE_mm)})
write_table(pd.DataFrame(out), "table_node_masking", "Node masking at inference (test sets).", "tab:masking")

conds = ["none", "tumour nodes masked", "context nodes masked"]
fig, axes = plt.subplots(1, len(C.MAIN_DATASETS), figsize=(11, 3.8))
for ax, ds in zip(np.atleast_1d(axes), C.MAIN_DATASETS):
    for k, cond in enumerate(conds):
        means, sds = [], []
        for m in GRAPH_MODELS:
            x = per[(per.dataset == ds) & (per.model == m) & (per.condition == cond)].MEE_mm
            means.append(x.mean()), sds.append(x.std() if len(x) > 1 else 0)
        ax.bar(np.arange(len(GRAPH_MODELS)) + (k - 1) * 0.27, means, 0.27, yerr=sds, capsize=2,
               color=PALETTE[k], label=cond)
    ax.set_xticks(range(len(GRAPH_MODELS)), [LABELS[m].replace(" (", "\n(") for m in GRAPH_MODELS])
    ax.set(title=ds, ylabel="MEE (mm)")
np.atleast_1d(axes)[0].legend(fontsize=9)
savefig(fig, "node_masking")
