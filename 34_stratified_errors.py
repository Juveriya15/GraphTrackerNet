"""
Step 34 - sensitivity to tumour characteristics (reviewer 1.11).

Error of GraphTrackerNet and the strongest baselines split by
  * tumour size (tertiles of equivalent radius)
  * distance of the tumour from the image border
  * tumour-to-background contrast (tertiles)
  * fraction of graph nodes that fall outside the field of view
Frame-level means with 95% bootstrap intervals (descriptive analysis).

Output: outputs/tables/table_stratified_<ds>.csv/.tex, outputs/figures/stratified/*.png/.pdf
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from gtn.engine import collect
from gtn.plotting import MODEL_COLOURS, savefig
from gtn.registry import ALL_MODELS, LABELS
from gtn.stats import bootstrap_ci
from gtn.tables import fmt_ci, write_table

allp = collect("main")
indom = allp[allp.test_file == allp.train_ds].copy()
models = [m for m in ALL_MODELS if m in indom.model.unique()]

for ds in C.MAIN_DATASETS:
    d = indom[indom.train_ds == ds].copy()
    if d.empty:
        continue
    ref = d[(d.model == d.model.iloc[0]) & (d.seed == d.seed.iloc[0])]
    q = ref.radius.quantile([1 / 3, 2 / 3]).values
    cq = ref.contrast.quantile([1 / 3, 2 / 3]).values
    d["Tumour size"] = pd.cut(d.radius, [-np.inf, q[0], q[1], np.inf], labels=["small", "medium", "large"])
    d["Border distance"] = pd.cut(d.border, [-np.inf, 0.1, 0.2, np.inf], labels=["< 10% FOV", "10-20% FOV", "> 20% FOV"])
    d["Contrast"] = pd.cut(d.contrast, [-np.inf, cq[0], cq[1], np.inf], labels=["low", "medium", "high"])
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, factor in zip(axes, ["Tumour size", "Border distance", "Contrast"]):
        levels = list(d[factor].cat.categories)
        width = 0.8 / len(models)
        for j, m in enumerate(models):
            ys, lo, hi = [], [], []
            for lev in levels:
                x = d[(d.model == m) & (d[factor] == lev)].err_mm.values
                mean, l, h = bootstrap_ci(x) if len(x) else (np.nan,) * 3
                ys.append(mean), lo.append(mean - l), hi.append(h - mean)
                rows.append({"Factor": factor, "Level": lev, "Model": LABELS[m], "Frames": len(x),
                             "MEE (mm) [95% CI]": fmt_ci(mean, l, h) if len(x) else "n/a"})
            xs = np.arange(len(levels)) + (j - len(models) / 2 + 0.5) * width
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=4, capsize=2, color=MODEL_COLOURS.get(m), label=LABELS[m])
        ax.set_xticks(range(len(levels)), levels)
        ax.set_title(factor)
    axes[0].set_ylabel("Mean Euclidean error (mm)")
    axes[-1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    savefig(fig, f"stratified_{ds}", "stratified")
    write_table(pd.DataFrame(rows), f"table_stratified_{ds}",
                f"Localisation error by tumour characteristics ({ds} test set).", f"tab:strat_{ds.lower()}",
                "All seeds pooled; frame-level bootstrap intervals.")
