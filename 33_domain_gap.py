"""
Step 33 - quantitative evidence for the domain gap between the datasets (reviewer 1.7).

  1. intensity histograms (whole frame and inside the tumour) after normalisation
  2. tumour size distributions in mm and as a fraction of the field of view
  3. t-SNE of GraphTrackerNet tumour embeddings from both datasets
     (model trained on each dataset in turn), coloured by dataset

Output: outputs/figures/domain_gap/*.png/.pdf, outputs/tables/table_domain_gap.csv/.tex
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from gtn.data import FrameDataset, all_test_pids, load_splits, make_loader
from gtn.engine import load_run_model, predict, run_path
from gtn.plotting import PALETTE, savefig
from gtn.registry import PROPOSED
from gtn.tables import write_table

rng = np.random.default_rng(0)
dsets = [d for d in C.MAIN_DATASETS if (C.SPLITS_DIR / f"{d}.json").exists()]

# 1 + 2: intensity and size --------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
rows = []
for i, ds in enumerate(dsets):
    pids = all_test_pids(ds)
    whole, inside, r_mm, r_frac = [], [], [], []
    for pid in pids:
        img = np.load(C.CACHE_DIR / ds / pid / "img.npy", mmap_mode="r")
        msk = np.load(C.CACHE_DIR / ds / pid / "mask.npy", mmap_mode="r")
        meta = np.load(C.CACHE_DIR / ds / pid / "meta.npz")
        idx = np.nonzero(~meta["empty"])[0]
        for t in rng.choice(idx, min(len(idx), 10), replace=False) if len(idx) else []:
            f = np.asarray(img[t], np.float32)
            m = np.asarray(msk[t]) > 0
            whole.append(rng.choice(f.ravel(), 2000))
            if m.any():
                inside.append(rng.choice(f[m], min(500, m.sum())))
        sx, sy = meta["spacing"]
        area_mm2 = meta["area"][idx] * sx * sy
        r_mm += list(np.sqrt(area_mm2 / math.pi))
        r_frac += list(meta["radius"][idx])
    whole, inside = np.concatenate(whole), np.concatenate(inside)
    ax[0].hist(whole, 60, density=True, histtype="step", lw=2, color=PALETTE[i], label=ds)
    ax[1].hist(inside, 60, density=True, histtype="step", lw=2, color=PALETTE[i], label=ds)
    ax[2].hist(r_mm, 40, density=True, histtype="step", lw=2, color=PALETTE[i], label=ds)
    rows.append({"Dataset": ds, "Median intensity (frame)": f"{np.median(whole):.2f}",
                 "Median intensity (tumour)": f"{np.median(inside):.2f}",
                 "Tumour radius, median (mm)": f"{np.median(r_mm):.1f}",
                 "Tumour radius, median (% FOV)": f"{100 * np.median(r_frac):.1f}"})
ax[0].set(title="Intensity, whole frame", xlabel="normalised intensity", ylabel="density")
ax[1].set(title="Intensity, inside tumour", xlabel="normalised intensity")
ax[2].set(title="Tumour size", xlabel="equivalent radius (mm)")
ax[0].legend()
savefig(fig, "intensity_and_size", "domain_gap")
write_table(pd.DataFrame(rows), "table_domain_gap", "Image and tumour statistics of the test sets.", "tab:domaingap")

# 3: embeddings ------------------------------------------------------------------
from sklearn.manifold import TSNE

for src in dsets:
    rd = run_path("main", src, PROPOSED, C.SEEDS[0])
    if not (rd / "best.pt").exists():
        continue
    model, _ = load_run_model(rd)
    Z, lab = [], []
    for ds in dsets:
        fd = FrameDataset(ds, load_splits(ds, C.SEEDS[0])["test"])
        if len(fd.items) > 1500:
            keep = rng.choice(len(fd.items), 1500, replace=False)
            fd.items = [fd.items[k] for k in sorted(keep)]
        _, z = predict(model, make_loader(fd, False), keep_embeddings=True)
        Z.append(z)
        lab += [ds] * len(z)
    Z = np.concatenate(Z)
    emb = TSNE(2, perplexity=min(30, max(5, len(Z) // 4)), init="pca", random_state=0).fit_transform(Z)
    fig, a = plt.subplots(figsize=(5, 4.5))
    lab = np.array(lab)
    for i, ds in enumerate(dsets):
        s = lab == ds
        a.scatter(emb[s, 0], emb[s, 1], s=4, alpha=0.6, color=PALETTE[i], label=ds)
    a.set(title=f"t-SNE of tumour embeddings (trained on {src})", xticks=[], yticks=[])
    a.legend(markerscale=4)
    savefig(fig, f"tsne_trained_on_{src}", "domain_gap")
