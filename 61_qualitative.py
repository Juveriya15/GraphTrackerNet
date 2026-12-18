"""
Step 61 - qualitative figures (reviewers 1.7, 1.10).

  qualitative_<ds>        4 test frames (25th/50th/75th/90th error percentile of
                          GraphTrackerNet) with every model's prediction
  graph_on_mri_<ds>       the graph the model actually builds: tumour, peri and
                          outer nodes, edges, anchor, prediction, ground truth
  failures_<train>_on_<test>  the 8 worst test frames, in-domain and cross-dataset
  adjacency               adjacency matrix of the proposed star graph
                          (+ outputs/results/adjacency_edges.json for the Methods)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config as C
from gtn.engine import collect, load_run_model, run_path
from gtn.graph import build_adjacency, edge_list, make_layout
from gtn.plotting import MODEL_COLOURS, savefig
from gtn.registry import ALL_MODELS, LABELS, PROPOSED
from gtn.utils import get_device, save_json

SEED = C.SEEDS[0]
GROUP_COL = {"tumour": "#00E000", "peri": "#56B4E9", "outer": "#E69F00", "grid": "#AAAAAA"}


def frame(ds, pid, t):
    meta = np.load(C.CACHE_DIR / ds / pid / "meta.npz")
    k = int(np.nonzero(meta["frame_idx"] == t)[0][0])
    img = np.load(C.CACHE_DIR / ds / pid / "img.npy", mmap_mode="r")[k].astype(np.float32)
    msk = np.load(C.CACHE_DIR / ds / pid / "mask.npy", mmap_mode="r")[k]
    return img, msk


def show(ax, img, msk):
    ax.imshow(img, cmap="gray", extent=(0, 1, 1, 0))
    if msk is not None and msk.any():
        ax.contour(np.linspace(0, 1, msk.shape[1]), np.linspace(0, 1, msk.shape[0]), msk, [0.5],
                   colors="yellow", linewidths=0.8)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlim(0, 1), ax.set_ylim(1, 0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


@torch.no_grad()
def graph_of(model, img):
    x = torch.from_numpy(img)[None, None].to(get_device())
    return {k: (v[0].cpu().numpy() if isinstance(v, torch.Tensor) else v) for k, v in model(x).items()}


def draw_graph(ax, model, out):
    raw = out["pos"]
    pos = raw.clip(0, 1)            # nodes outside the field of view are drawn hollow on the border
    oov = ((raw < 0) | (raw > 1)).any(-1)
    A = model.adj.cpu().numpy()
    for i, j in zip(*np.nonzero(np.triu(A, 1))):
        ax.plot(pos[[i, j], 0], pos[[i, j], 1], color="white", lw=0.5, alpha=0.6)
    for p, g, o in zip(pos, model.groups, oov):
        ax.scatter(*p, s=22, facecolors="none" if o else GROUP_COL[g], edgecolors=GROUP_COL[g] if o else "black",
                   linewidths=1.0 if o else 0.4, zorder=3)
    ax.scatter(*out["anchor"], marker="+", s=60, color="cyan", zorder=4)


allp = collect("main")
if allp.empty:
    sys.exit("Run 11_train_main.py first.")

# adjacency ---------------------------------------------------------------------
layout = make_layout("4+8")
A = build_adjacency(layout, "star")
save_json({"nodes": [f"{i}:{n['group']}" for i, n in enumerate(layout)], "edges": edge_list(A),
           "offsets_in_radius_units": [[round(n["dx"], 3), round(n["dy"], 3)] for n in layout]},
          C.RESULTS_DIR / "adjacency_edges.json")
fig, ax = plt.subplots(figsize=(4, 4))
ax.imshow(A.numpy(), cmap="Greys")
names = ["T-sup", "T-inf", "T-left", "T-right", "P-sup", "P-inf", "P-left", "P-right", "O-NE", "O-NW", "O-SE", "O-SW"]
ax.set_xticks(range(12), names, rotation=90, fontsize=8), ax.set_yticks(range(12), names, fontsize=8)
ax.set_title("Adjacency of the 4+8 star graph")
ax.grid(False)
savefig(fig, "adjacency")

for ds in C.MAIN_DATASETS:
    d = allp[(allp.train_ds == ds) & (allp.test_file == ds) & (allp.seed == SEED)]
    dd = d[d.model == PROPOSED]
    if dd.empty:
        continue
    rd = run_path("main", ds, PROPOSED, SEED)
    model, _ = load_run_model(rd)

    # qualitative comparison
    picks = [dd.iloc[(dd.err - dd.err.quantile(q)).abs().argmin()] for q in (0.25, 0.5, 0.75, 0.9)]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
    for ax, r in zip(axes, picks):
        img, msk = frame(ds, r.pid, r.t)
        show(ax, img, msk)
        ax.scatter(r.gt_x, r.gt_y, marker="*", s=140, color="lime", edgecolors="black", zorder=5, label="ground truth")
        for m in ALL_MODELS:
            x = d[(d.model == m) & (d.pid == r.pid) & (d.t == r.t)]
            if len(x):
                ax.scatter(x.pred_x, x.pred_y, s=36, marker="o" if m == PROPOSED else "x",
                           color=MODEL_COLOURS[m], zorder=4, label=LABELS[m])
        ax.set_title(f"{r.pid} t={r.t}\nGraphTrackerNet error {r.err_mm:.1f} mm", fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.08))
    savefig(fig, f"qualitative_{ds}")

    # graph on MRI
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, r in zip(axes, picks[:3]):
        img, msk = frame(ds, r.pid, r.t)
        out = graph_of(model, img)
        show(ax, img, msk)
        draw_graph(ax, model, out)
        ax.scatter(r.gt_x, r.gt_y, marker="*", s=140, color="lime", edgecolors="black", zorder=5)
        ax.scatter(*out["loc"], marker="x", s=60, color="red", zorder=5)
        ax.set_title(f"{r.pid} t={r.t}", fontsize=9)
    savefig(fig, f"graph_on_mri_{ds}")

    # failure cases (in-domain and cross-dataset)
    for test in C.MAIN_DATASETS:
        f = rd / f"pred_{test}.csv.gz"
        if not f.exists():
            continue
        p = pd.read_csv(f).sort_values("err", ascending=False)
        p = p.drop_duplicates("pid").head(8)   # one frame per patient
        fig, axes = plt.subplots(2, 4, figsize=(12, 6.4))
        for ax in axes.ravel()[len(p):]:
            ax.axis("off")
        for ax, (_, r) in zip(axes.ravel(), p.iterrows()):
            img, msk = frame(test, r.pid, r.t)
            out = graph_of(model, img)
            show(ax, img, msk)
            draw_graph(ax, model, out)
            ax.scatter(r.gt_x, r.gt_y, marker="*", s=120, color="lime", edgecolors="black", zorder=5)
            ax.scatter(r.pred_x, r.pred_y, marker="x", s=60, color="red", zorder=5)
            ax.set_title(f"{r.pid} t={r.t}: {r.err_mm:.1f} mm", fontsize=8)
        fig.suptitle(f"Largest errors: trained on {ds}, tested on {test} "
                     f"(yellow = tumour outline, green star = truth, red x = prediction, cyan + = graph anchor)", fontsize=9)
        savefig(fig, f"failures_{ds}_on_{test}", "failure_cases")
print("Done.")
