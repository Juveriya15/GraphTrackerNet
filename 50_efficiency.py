"""
Step 50 - end-to-end computational cost (reviewer 1.9, Phase 0 issue 7).

Timing covers the full pipeline: image -> CNN encoder -> coarse anchor ->
graph construction (node placement + feature sampling) -> GCN -> centroid.
The submitted 29.2K parameters / 1.52 ms covered only the GCN head on
pre-computed node features.

Measured for every model: parameters (encoder / rest / total), latency at
batch size 1 on GPU (if available) and CPU, throughput at batch 32, peak GPU
memory. Untrained weights are used; cost does not depend on the weights.

Output: outputs/tables/table_efficiency.csv/.tex, outputs/figures/efficiency.png/.pdf
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config as C
from gtn.plotting import MODEL_COLOURS, savefig
from gtn.registry import ALL_MODELS, LABELS, build_model, count_parameters
from gtn.tables import write_table
from gtn.utils import save_json, environment_report

ap = argparse.ArgumentParser()
ap.add_argument("--warmup", type=int, default=5 if C.QUICK else 30)
ap.add_argument("--iters", type=int, default=10 if C.QUICK else 300)
ap.add_argument("--cpu-threads", type=int, default=4)
args = ap.parse_args()


@torch.no_grad()
def latency(model, device, batch, iters, warmup):
    x = torch.rand(batch, 1, C.IMG_SIZE, C.IMG_SIZE, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return np.array(times) * 1000


rows = []
devices = [torch.device("cuda")] if torch.cuda.is_available() else []
devices.append(torch.device("cpu"))
torch.set_num_threads(args.cpu_threads)
for m in ALL_MODELS:
    model = build_model(m).eval()
    pc = count_parameters(model)
    r = {"Model": LABELS[m], "Params total": f"{pc['total'] / 1e3:.1f}K",
         "Params encoder": f"{pc['encoder'] / 1e3:.1f}K" if pc["encoder"] else "-",
         "Params graph+heads": f"{pc['rest'] / 1e3:.1f}K", "_params": pc["total"]}
    for dev in devices:
        model = model.to(dev)
        it = args.iters if dev.type == "cuda" else max(5, args.iters // 5)
        lat = latency(model, dev, 1, it, args.warmup)
        thr_ms = latency(model, dev, 32, max(3, it // 10), 2)
        tag = "GPU" if dev.type == "cuda" else "CPU"
        r[f"{tag} latency b=1 (ms)"] = f"{np.median(lat):.2f} (p95 {np.percentile(lat, 95):.2f})"
        r[f"{tag} throughput (frames/s)"] = f"{32 / (np.median(thr_ms) / 1000):.0f}"
        r[f"_{tag}_ms"] = float(np.median(lat))
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            latency(model, dev, 1, 5, 1)
            r["GPU peak memory (MB)"] = f"{torch.cuda.max_memory_allocated() / 2**20:.0f}"
    rows.append(r)
    print(r)
df = pd.DataFrame(rows)
df.to_csv(C.RESULTS_DIR / "efficiency_raw.csv", index=False)
env = environment_report()
write_table(df[[c for c in df.columns if not c.startswith("_")]], "table_efficiency",
            f"End-to-end computational cost at {C.IMG_SIZE}x{C.IMG_SIZE} input.", "tab:efficiency",
            f"GPU: {env.get('gpu')}; CPU threads: {args.cpu_threads}. Median over repeated runs.")
save_json(env, C.RESULTS_DIR / "efficiency_environment.json")

col = "_GPU_ms" if "_GPU_ms" in df else "_CPU_ms"
fig, ax = plt.subplots(figsize=(6, 4))
for m, (_, r) in zip(ALL_MODELS, df.iterrows()):
    ax.scatter(r["_params"] / 1e6, r[col], s=60, color=MODEL_COLOURS.get(m), label=LABELS[m])
ax.set(xscale="log", xlabel="parameters (millions, log scale)",
       ylabel=f"{'GPU' if col == '_GPU_ms' else 'CPU'} latency per frame (ms)")
ax.legend(fontsize=8)
savefig(fig, "efficiency")
