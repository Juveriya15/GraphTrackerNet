"""
Step 41 - learned channel-attention weights (interpretability).

In the code, channel attention is a learnable per-channel vector passed
through a sigmoid (Eq. 4); this script reports the top-10 channels per
dataset (mean ± SD over seeds) and how many of them are shared.

Output: outputs/tables/table_channel_importance.csv/.tex, outputs/figures/channel_importance.png/.pdf
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from gtn.engine import load_run_model, run_path
from gtn.plotting import PALETTE, savefig
from gtn.registry import PROPOSED
from gtn.tables import write_table

W = {}
for ds in C.MAIN_DATASETS:
    ws = []
    for seed in C.SEEDS:
        rd = run_path("main", ds, PROPOSED, seed)
        if (rd / "best.pt").exists():
            model, _ = load_run_model(rd)
            ws.append(model.channel_weights().detach().cpu().numpy())
    if ws:
        W[ds] = np.stack(ws)
if not W:
    sys.exit("No main GraphTrackerNet runs found.")

rows, tops = [], {}
fig, axes = plt.subplots(1, len(W), figsize=(5.5 * len(W), 3.6))
for i, (ax, (ds, w)) in enumerate(zip(np.atleast_1d(axes), W.items())):
    mean, sd = w.mean(0), w.std(0)
    top = np.argsort(mean)[::-1][:10]
    tops[ds] = set(top.tolist())
    ax.bar(range(10), mean[top], yerr=sd[top], color=PALETTE[i], capsize=2)
    ax.set_xticks(range(10), [str(c) for c in top])
    ax.set(title=f"{ds}: top-10 channels", xlabel="channel", ylabel="attention weight")
    for r, c in enumerate(top):
        rows.append({"Dataset": ds, "Rank": r + 1, "Channel": int(c), "Weight": f"{mean[c]:.3f} ± {sd[c]:.3f}"})
savefig(fig, "channel_importance")
note = ""
if len(tops) == 2:
    a, b = tops.values()
    note = f"Channels in both top-10 lists: {sorted(a & b)}. Note: channel indices are only comparable within one trained encoder."
write_table(pd.DataFrame(rows), "table_channel_importance", "Learned channel-attention weights.", "tab:channels", note)
print(note)
