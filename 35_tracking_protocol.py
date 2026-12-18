"""
Step 35 - TrackRAD tracking protocol (first-frame outline given).

In TrackRAD2025 the tumour outline of the first frame of each cine series is
given (A_xxx_first_label.mha), as it is at the start of an MR-linac treatment.
This step evaluates the already trained graph models under that protocol; no
model is retrained.

  first : the graph is centred on the first-frame centroid in every frame
  track : the graph is centred on the model's own estimate from the previous
          frame (first frame: the given outline), i.e. causal online tracking
  static reference : the tumour is assumed not to move from the first frame

The first annotated frame is the given input and is not scored. Every other
tumour frame of the test patients of each fold is scored.

Output: outputs/results/tracking_per_seed.csv, tracking_patients.csv,
        tracking_significance.csv, outputs/tables/table_tracking.csv/.tex
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch

import config as C
from gtn.data import FrameDataset, collate, load_splits
from gtn.engine import load_run_model, run_path
from gtn.registry import GRAPH_MODELS, LABELS, PROPOSED
from gtn.stats import bootstrap_ci, holm, paired_comparison, patient_means, format_p
from gtn.tables import fmt_ci, fmt_mean_sd, write_table
from gtn.utils import banner

DS = "TRACKRAD"
rows = []


@torch.no_grad()
def run_patient(model, pid, seed, mname):
    ds = FrameDataset(DS, [pid], augment="none", with_mask=False)
    if len(ds) < 2:
        return
    dev = next(model.parameters()).device
    first = collate([ds[0]])
    c0 = first["cent"].to(dev)
    r0 = first["radius"].to(dev)
    prev = c0.clone()
    for i in range(1, len(ds)):
        b = collate([ds[i]])
        img = b["img"].to(dev)
        gt = b["cent"].numpy()[0]
        mm = b["mm_scale"].numpy()[0]
        res = {}
        for mode, anchor in (("first", c0), ("track", prev)):
            out = model(img, anchor=anchor.clamp(0, 1), radius=r0)
            res[mode] = out["loc"]
        prev = res["track"].detach().clamp(0, 1)
        for mode, loc in (("first", res["first"].cpu().numpy()[0]), ("track", res["track"].cpu().numpy()[0]),
                          ("static", c0.cpu().numpy()[0])):
            d = (loc - gt) * mm
            rows.append({"model": mname if mode != "static" else "static", "protocol": mode, "seed": seed,
                         "pid": pid, "t": b["t"][0], "err_mm": float(np.hypot(*d))})


for m in GRAPH_MODELS:
    for seed in C.SEEDS:
        rd = run_path("main", DS, m, seed)
        if not (rd / "best.pt").exists():
            continue
        banner(f"TRACKING | {m} | seed {seed}")
        model, info = load_run_model(rd)
        for pid in load_splits(DS, seed)["test"]:
            run_patient(model, pid, seed, m)

if not rows:
    sys.exit("no trained TRACKRAD graph models found (run 11_train_main.py first)")

df = pd.DataFrame(rows)
# the static reference does not depend on the model: keep one copy
static = df[df.protocol == "static"].drop_duplicates(["seed", "pid", "t"])
df = pd.concat([df[df.protocol != "static"], static])
per_seed = (df.groupby(["model", "protocol", "seed"])
              .agg(MEE_mm=("err_mm", "mean"), P95_mm=("err_mm", lambda s: s.quantile(0.95)),
                   n_frames=("err_mm", "size")).reset_index())
per_seed.to_csv(C.RESULTS_DIR / "tracking_per_seed.csv", index=False)
pat = df.groupby(["model", "protocol", "pid"]).err_mm.mean().reset_index()
pat.to_csv(C.RESULTS_DIR / "tracking_patients.csv", index=False)

# main-protocol (no first frame) result of the same models, for reference
main_rows = []
for m in GRAPH_MODELS:
    ps = []
    for seed in C.SEEDS:
        f = run_path("main", DS, m, seed) / f"pred_{DS}.csv.gz"
        if f.exists():
            ps.append(pd.read_csv(f).err_mm.mean())
    if ps:
        main_rows.append((m, ps))

table = []
order = [("static", "static")] + [(m, p) for m in GRAPH_MODELS for p in ("first", "track")]
names = {"first": "graph centred on first-frame position", "track": "online tracking (previous estimate)",
         "static": "no motion after first frame"}
for m, p in order:
    s = per_seed[(per_seed.model == m) & (per_seed.protocol == p)]
    if s.empty:
        continue
    pm = pat[(pat.model == m) & (pat.protocol == p)].set_index("pid").err_mm
    mu, lo, hi = bootstrap_ci(pm.values)
    table.append({"Model": "Reference" if m == "static" else LABELS[m], "Protocol": names[p],
                  "MEE (mm)": fmt_mean_sd(s.MEE_mm), "P95 (mm)": fmt_mean_sd(s.P95_mm),
                  "MEE 95% CI (mm)": fmt_ci(mu, lo, hi)})
for m, ps in main_rows:
    table.append({"Model": LABELS[m], "Protocol": "no first-frame information (main protocol)",
                  "MEE (mm)": fmt_mean_sd(ps), "P95 (mm)": "", "MEE 95% CI (mm)": ""})
write_table(pd.DataFrame(table), "table_tracking",
            "TrackRAD with the first-frame outline given (TrackRAD2025 protocol), 5-fold patient-level CV.",
            "tab:tracking",
            "The first annotated frame is the input and is not scored. No model was retrained.")

# significance: proposed model vs the static reference, and track vs first
st = pat[pat.protocol == "static"].set_index("pid").err_mm
sig = []
for p in ("first", "track"):
    g = pat[(pat.model == PROPOSED) & (pat.protocol == p)].set_index("pid").err_mm
    if len(g):
        r = paired_comparison(g, st)
        r["comparison"] = f"{p} vs static"
        sig.append(r)
if sig:
    s = pd.DataFrame(sig)
    s["p_holm"] = holm(s.p_value.tolist())
    s.to_csv(C.RESULTS_DIR / "tracking_significance.csv", index=False)
    for _, r in s.iterrows():
        print(f"  {LABELS[PROPOSED]} {r.comparison}: diff {r.mean_diff:.2f} mm "
              f"[{r.diff_ci_low:.2f}, {r.diff_ci_high:.2f}], p(Holm) {format_p(r.p_holm)}, r {r.rank_biserial:.2f}")
print(pd.DataFrame(table).to_string(index=False))
