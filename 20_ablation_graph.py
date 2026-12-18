"""
Step 20 - graph-configuration study and extended ablations (reviewers 1.2, 1.6, 1.3).

Every variant changes ONE thing relative to the proposed model
(D_Full: 4+8 nodes, peri ring 2r, outer ring 3.5r, star connectivity,
2 GCN layers, channel attention vector, exp node weighting, lambda = 1):

  layout        1+8, 4+4peri, 4+4outer, 4+16, 8+8, grid (all 16x16 cells)
  radii         peri 1.5r / 2.5r, outer 3.0r / 4.0r
  depth         1, 3, 4 GCN layers
  connectivity  full, knn (k=3), tumour_only
  attention     SE block, GAT layers instead of GCN
  weighting     inverse distance, learnable
  lambda        0, 0.25, 0.5 (temporal datasets only)

The proposed configuration itself is taken from the main experiment
(same seeds), unless --max-train-patients is given, in which case it is
retrained on the same reduced training set.

Usage: python 20_ablation_graph.py [--datasets TRACKRAD BraTS] [--groups layout radii ...]
                                   [--max-train-patients 50]
Output: outputs/tables/table_graph_config.csv/.tex, table_ablation_extended.csv/.tex,
        outputs/results/ablation_per_seed.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import config as C
from gtn.data import load_splits
from gtn.engine import evaluate_run, metrics, run_path, train_run, tuned_hparams
from gtn.tables import fmt_mean_sd, write_table
from gtn.utils import banner

BASE = dict(layout="4+8", peri_r=2.0, outer_r=3.5, connectivity="star", depth=2, conv="gcn",
            attention="vector", weighting="exp")

EXPERIMENTS = {
    "layout": {f"layout {k}": {"layout": k} for k in ["1+8", "4+4peri", "4+4outer", "4+16", "8+8", "grid"]},
    "radii": {"peri 1.5r": {"peri_r": 1.5}, "peri 2.5r": {"peri_r": 2.5},
              "outer 3.0r": {"outer_r": 3.0}, "outer 4.0r": {"outer_r": 4.0}},
    "depth": {f"{k} GCN layer{'s' if k > 1 else ''}": {"depth": k} for k in [1, 3, 4]},
    "connectivity": {f"{k} graph": {"connectivity": k} for k in ["full", "knn", "tumour_only"]},
    "attention": {"SE attention": {"attention": "se"}, "GAT layers": {"conv": "gat"}},
    "weighting": {"inverse-distance weights": {"weighting": "inv"}, "learnable weights": {"weighting": "learn"}},
    "lambda": {f"lambda {k}": {"_lambda": k} for k in [0.0, 0.25, 0.5]},
}

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="*", default=C.MAIN_DATASETS)
ap.add_argument("--groups", nargs="*", default=list(EXPERIMENTS))
ap.add_argument("--seeds", nargs="*", type=int, default=None,
                help="default: ABLATION_SEEDS, or all SEEDS (= all folds) for a cross-validated dataset")
ap.add_argument("--max-train-patients", type=int, default=None)
args = ap.parse_args()

rows = []
for ds in args.datasets:
    temporal = C.load_datasets()[ds]["temporal"]
    seeds = args.seeds or (C.SEEDS if C.is_cv(ds) else C.ABLATION_SEEDS)

    def sub_train(seed):
        return load_splits(ds, seed)["train"][: args.max_train_patients] if args.max_train_patients else None
    hp = tuned_hparams("D_Full", ds)
    exp_name = "ablation" if not args.max_train_patients else f"ablation_sub{args.max_train_patients}"

    # proposed configuration
    for seed in seeds:
        if args.max_train_patients:
            rd = run_path(exp_name, ds, "proposed", seed)
            train_run(rd, "GTN", ds, seed, overrides=BASE, train_pids=sub_train(seed), **hp)
        else:
            rd = run_path("main", ds, "D_Full", seed)
            if not (rd / "best.pt").exists():
                train_run(rd, "D_Full", ds, seed, **hp)
        rows.append({"dataset": ds, "group": "proposed", "variant": "proposed (4+8, 2r/3.5r, star, 2 GCN)",
                     "seed": seed, **metrics(evaluate_run(rd, ds))})

    for group in args.groups:
        for name, change in EXPERIMENTS[group].items():
            if "_lambda" in change and not temporal:
                continue
            ov = dict(BASE)
            lam = change.get("_lambda")
            ov.update({k: v for k, v in change.items() if not k.startswith("_")})
            tag = name.replace(" ", "_").replace("+", "p").replace(".", "")
            for seed in seeds:
                banner(f"ABLATION | {ds} | {group}: {name} | seed {seed}")
                rd = run_path(exp_name, ds, tag, seed)
                train_run(rd, "GTN", ds, seed, overrides=ov, lam=lam, train_pids=sub_train(seed), **hp)
                rows.append({"dataset": ds, "group": group, "variant": name, "seed": seed,
                             **metrics(evaluate_run(rd, ds))})

per = pd.DataFrame(rows)
per.to_csv(C.RESULTS_DIR / f"{'ablation' if not args.max_train_patients else 'ablation_sub'}_per_seed.csv", index=False)


def summarise(groups, name, caption):
    out = []
    sub = per[per.group.isin(["proposed"] + groups)]
    for (g, v), d in sub.groupby(["group", "variant"], sort=False):
        r = {"Group": g, "Variant": v}
        for ds in args.datasets:
            x = d[d.dataset == ds]
            r[f"{ds} MEE (mm)"] = fmt_mean_sd(x.MEE_mm) if len(x) else "n/a"
            if ds == "TRACKRAD" and "FORE_MEE_mm" in x:
                r[f"{ds} next-frame (mm)"] = fmt_mean_sd(x.FORE_MEE_mm) if len(x) else "n/a"
        out.append(r)
    if out:
        write_table(pd.DataFrame(out), name, caption, f"tab:{name}",
                    "Each row changes one element of the proposed configuration. Mean ± SD over seeds.")


summarise([g for g in ["layout", "radii"] if g in args.groups], "table_graph_config",
          "Graph-configuration study: number and placement of nodes.")
summarise([g for g in ["depth", "connectivity", "attention", "weighting", "lambda"] if g in args.groups],
          "table_ablation_extended", "Extended ablation: depth, connectivity, attention, node weighting and lambda.")
