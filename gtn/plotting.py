"""Common figure style (reviewer 1.10): large labels, colour-blind-safe palette, 600 dpi PNG + vector PDF."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

# Okabe-Ito palette (colour-blind safe)
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
MODEL_COLOURS = {
    "CNN": "#999999", "ResNet18": "#56B4E9", "SwinUNETR": "#0072B2", "nnUNet": "#009E73",
    "A_GNN": "#F0E442", "B_CA": "#E69F00", "C_NW": "#CC79A7", "D_Full": "#D55E00",
}

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 12, "xtick.labelsize": 10,
    "ytick.labelsize": 10, "legend.fontsize": 10, "figure.dpi": 110, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def savefig(fig, name: str, sub: str = "") -> None:
    out = C.FIG_DIR / sub if sub else C.FIG_DIR
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=600)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print(f"  figure: {out / name}.png/.pdf")
