"""
Step 60 - quantitative figures for the revised manuscript (reviewer 1.10).

  main_results            patient-level mean error with 95% CI, every model, both datasets
  ablation_forest_<ds>    every ablation variant vs the proposed configuration
  radius_sensitivity      error vs peri / outer ring distance
  cross_dataset           in-domain vs zero-shot vs strong augmentation vs few-shot
  learning_curves         validation error per epoch, GraphTrackerNet and baselines

Run after the scripts whose results you want plotted (11/12, 20, 30).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from gtn.engine import collect
from gtn.plotting import MODEL_COLOURS, PALETTE, savefig
from gtn.registry import ALL_MODELS, LABELS, PROPOSED
from gtn.stats import bootstrap_ci, patient_means

# main results ----------------------------------------------------------------
allp = collect("main")
if not allp.empty:
    indom = allp[allp.test_file == allp.train_ds]
    dss = [d for d in C.MAIN_DATASETS if d in indom.train_ds.unique()]
    fig, axes = plt.subplots(1, len(dss), figsize=(6 * len(dss), 4), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        d = indom[indom.train_ds == ds]
        models = [m for m in ALL_MODELS if m in d.model.unique()]
        for i, m in enumerate(models):
            mean, lo, hi = bootstrap_ci(patient_means(d[d.model == m], "err_mm").values)
            ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="o", ms=7, capsize=3,
                        color=MODEL_COLOURS[m], mec="black" if m == PROPOSED else None)
        ax.set_yticks(range(len(models)), [LABELS[m] for m in models])
        ax.invert_yaxis()
        ax.set(xlabel="Mean Euclidean error (mm), patient-level 95% CI", title=C.load_datasets()[ds]["label"])
    savefig(fig, "main_results")

    # learning curves
    fig, axes = plt.subplots(1, len(dss), figsize=(6 * len(dss), 3.6), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        for m in ALL_MODELS:
            h = C.RUNS_DIR / "main" / ds / m / f"seed{C.SEEDS[0]}" / "history.csv"
            if h.exists():
                hd = pd.read_csv(h)
                ax.plot(hd.epoch, hd.val_mee, color=MODEL_COLOURS[m], label=LABELS[m], lw=2 if m == PROPOSED else 1)
        ax.set(title=ds, xlabel="epoch", ylabel="validation MEE (normalised)", yscale="log")
    axes[0][-1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    savefig(fig, "learning_curves")

# ablations -------------------------------------------------------------------
p = C.RESULTS_DIR / "ablation_per_seed.csv"
if p.exists():
    ab = pd.read_csv(p)
    for ds, d in ab.groupby("dataset"):
        g = d.groupby(["group", "variant"], sort=False).MEE_mm.agg(["mean", "std"]).reset_index()
        base = g[g.group == "proposed"]["mean"].values[0]
        fig, ax = plt.subplots(figsize=(7, 0.32 * len(g) + 1.2))
        groups = list(dict.fromkeys(g.group))
        for i, r in g.iterrows():
            ax.errorbar(r["mean"], i, xerr=0 if np.isnan(r["std"]) else r["std"], fmt="o", capsize=2,
                        color=PALETTE[groups.index(r.group) % len(PALETTE)])
        ax.axvline(base, color="black", ls="--", lw=1)
        ax.set_yticks(range(len(g)), g.variant)
        ax.invert_yaxis()
        ax.set(xlabel="MEE (mm), mean ± SD over seeds", title=f"Ablations - {ds} (dashed: proposed)")
        savefig(fig, f"ablation_forest_{ds}")

    rad = ab[ab.group.isin(["radii", "proposed"])]
    if len(rad):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for ds_i, (ds, d) in enumerate(rad.groupby("dataset")):
            base = d[d.group == "proposed"].MEE_mm
            for ax, ring, vals in [(axes[0], "peri", [1.5, 2.0, 2.5]), (axes[1], "outer", [3.0, 3.5, 4.0])]:
                ys, es = [], []
                for v in vals:
                    sel = base if v in (2.0, 3.5) else d[d.variant == f"{ring} {v:.1f}r"].MEE_mm
                    ys.append(sel.mean()), es.append(sel.std() if len(sel) > 1 else 0)
                ax.errorbar(vals, ys, yerr=es, marker="o", capsize=3, color=PALETTE[ds_i], label=ds)
                ax.set(xlabel=f"{ring} ring distance (x tumour radius)", ylabel="MEE (mm)")
        axes[0].legend()
        savefig(fig, "radius_sensitivity")

# cross-dataset -----------------------------------------------------------------
p = C.RESULTS_DIR / "cross_per_seed.csv"
if p.exists():
    cr = pd.read_csv(p)
    d = cr[cr.model == PROPOSED]
    settings = list(dict.fromkeys(d.setting))
    combos = list(dict.fromkeys(zip(d.train, d.test)))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.8 / len(settings)
    for k, s in enumerate(settings):
        ys, es = [], []
        for tr, te in combos:
            x = d[(d.setting == s) & (d.train == tr) & (d.test == te)].MEE_mm
            ys.append(x.mean() if len(x) else np.nan), es.append(x.std() if len(x) > 1 else 0)
        ax.bar(np.arange(len(combos)) + (k - len(settings) / 2 + 0.5) * w, ys, w, yerr=es, capsize=2,
               color=PALETTE[k], label=s)
    ax.set_xticks(range(len(combos)), [f"train {a}\ntest {b}" for a, b in combos])
    ax.set(ylabel="MEE (mm)", title="GraphTrackerNet: in-domain and cross-dataset")
    ax.legend(fontsize=9)
    savefig(fig, "cross_dataset")
print("Done.")
