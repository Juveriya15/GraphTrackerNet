"""
Step 12 - main results tables with confidence intervals and patient-level
statistics (reviewers 1.5, 1.6, 1.8). Replaces the old Tables 3 and 4 and the
Wilcoxon / effect-size figures.

Tables written to outputs/tables/:
  table3_main_<ds>        all models: MEE, RMSE, MAE (Eq. 9), median, P95 in mm
                          (mean ± SD over seeds) + patient-level 95% CI of MEE
  table4_ablation         Models A-D on both datasets
  table_significance      GraphTrackerNet vs every other model: mean paired
                          difference with 95% CI, Wilcoxon p (Holm), rank-biserial r
  table_forecasting       next-frame error on TrackRAD vs a "no motion" reference
  table_oracle_anchor     graph models with model-estimated vs ground-truth anchor
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import config as C
from gtn.engine import collect, metrics
from gtn.registry import ALL_MODELS, GRAPH_MODELS, LABELS, PROPOSED
from gtn.stats import bootstrap_ci, format_p, holm, paired_comparison, patient_means
from gtn.tables import fmt_ci, fmt_mean_sd, write_table
from gtn.utils import banner, save_json

banner("Main results")
allp = collect("main")
if allp.empty:
    sys.exit("No predictions found: run 11_train_main.py first.")
indom = allp[allp.test_file == allp.train_ds]
oracle = allp[allp.test_file == allp.train_ds + "_oracle"]

per_seed_rows, summary = [], {}
for ds in C.MAIN_DATASETS:
    d = indom[indom.train_ds == ds]
    if d.empty:
        continue
    rows = []
    for m in [x for x in ALL_MODELS if x in d.model.unique()]:
        dm = d[d.model == m]
        seeds = [metrics(g) | {"seed": s} for s, g in dm.groupby("seed")]
        sdf = pd.DataFrame(seeds)
        for r in seeds:
            per_seed_rows.append({"dataset": ds, "model": m, **r})
        pm = patient_means(dm, "err_mm")
        mean, lo, hi = bootstrap_ci(pm.values)
        summary.setdefault(ds, {})[m] = {"MEE_mm_patient_mean": mean, "ci": [lo, hi], "n_seeds": len(sdf)}
        rows.append({
            "Model": LABELS[m],
            "MEE (mm)": fmt_mean_sd(sdf.MEE_mm), "RMSE (mm)": fmt_mean_sd(sdf.RMSE_mm),
            "MAE (mm)": fmt_mean_sd(sdf.MAE_mm), "Median (mm)": fmt_mean_sd(sdf.median_mm),
            "P95 (mm)": fmt_mean_sd(sdf.p95_mm), "MEE 95% CI (mm)": fmt_ci(mean, lo, hi),
            "MEE (norm.)": fmt_mean_sd(sdf.MEE, 4),
        })
    n_pat = d.pid.nunique()
    if C.is_cv(ds):   # every patient tested once per model: count frames of one model
        n_fr = int((d.model == d.model.iloc[0]).sum())
    else:
        n_fr = len(d) // max(1, d.groupby(["model", "seed"]).ngroups)
    write_table(pd.DataFrame(rows), f"table3_main_{ds}",
                f"Tumour centroid localisation on the {C.load_datasets()[ds]['label']} test set "
                f"({n_pat} patients, {n_fr} tumour frames).", f"tab:main_{ds.lower()}",
                ("Patient-level %d-fold cross-validation: mean ± SD over folds; " % C.CV_FOLDS[ds] if C.is_cv(ds)
                 else "Mean ± SD over training seeds; ") + "95% CI by patient-level bootstrap. Lower is better.")

pd.DataFrame(per_seed_rows).to_csv(C.RESULTS_DIR / "main_metrics_per_seed.csv", index=False)

# ---- Table 4: graph ablation on both datasets -------------------------------
rows = []
for m in GRAPH_MODELS:
    r = {"Model": LABELS[m]}
    for ds in C.MAIN_DATASETS:
        ps = pd.DataFrame([x for x in per_seed_rows if x["dataset"] == ds and x["model"] == m])
        r[f"{ds} MEE (mm)"] = fmt_mean_sd(ps.MEE_mm) if len(ps) else "n/a"
        r[f"{ds} P95 (mm)"] = fmt_mean_sd(ps.p95_mm) if len(ps) else "n/a"
    rows.append(r)
write_table(pd.DataFrame(rows), "table4_ablation", "Component ablation of GraphTrackerNet (test sets).",
            "tab:ablation", "CA = channel attention, NW = proximity-aware node weighting. Mean ± SD over seeds.")

# ---- Significance -----------------------------------------------------------
rows = []
for ds in C.MAIN_DATASETS:
    d = indom[indom.train_ds == ds]
    if PROPOSED not in d.model.unique():
        continue
    prop = patient_means(d[d.model == PROPOSED], "err_mm")
    comps = []
    for m in [x for x in ALL_MODELS if x != PROPOSED and x in d.model.unique()]:
        comps.append((m, paired_comparison(prop, patient_means(d[d.model == m], "err_mm"))))
    adj = holm([c[1]["p_value"] for c in comps])
    for (m, c), pa in zip(comps, adj):
        rows.append({
            "Dataset": ds, "Comparison": f"GraphTrackerNet vs {LABELS[m]}", "Patients": c["n_patients"],
            "Mean diff. (mm) [95% CI]": fmt_ci(c["mean_diff"], c["diff_ci_low"], c["diff_ci_high"]),
            "p (Holm)": format_p(pa), "Rank-biserial r": f"{c['rank_biserial']:.2f}" if not np.isnan(c["rank_biserial"]) else "n/a",
            "_p_raw": c["p_value"], "_p_holm": pa, "_diff": c["mean_diff"],
        })
sig = pd.DataFrame(rows)
if len(sig):
    sig.to_csv(C.RESULTS_DIR / "significance_raw.csv", index=False)
    write_table(sig[[c for c in sig.columns if not c.startswith("_")]], "table_significance",
                "Patient-level comparison of GraphTrackerNet with every other model.", "tab:significance",
                "Difference = other model minus GraphTrackerNet (positive favours GraphTrackerNet). "
                "Wilcoxon signed-rank test on per-patient mean errors, Holm-corrected.")

# ---- Forecasting (temporal datasets only) ---------------------------------
rows = []
for ds, info in C.load_datasets().items():
    if not info["temporal"] or ds not in C.MAIN_DATASETS:
        continue
    d = indom[(indom.train_ds == ds)]
    for m in [x for x in ALL_MODELS if x in d.model.unique()]:
        dm = d[d.model == m]
        if "fore_err_mm" not in dm or dm.fore_err_mm.isna().all():
            continue
        per = dm.groupby("seed").agg(f=("fore_err_mm", "mean"), s=("static_err_mm", "mean"))
        rows.append({"Model": LABELS[m], "Next-frame MEE (mm)": fmt_mean_sd(per.f),
                     "No-motion reference (mm)": fmt_mean_sd(per.s)})
if rows:
    write_table(pd.DataFrame(rows), "table_forecasting",
                "One-frame-ahead centroid forecasting on TrackRAD2025 (test set).", "tab:forecast",
                "No-motion reference = predicting that the tumour does not move from the current ground-truth position.")

# ---- Oracle-anchor reference -------------------------------------------------
rows = []
for ds in C.MAIN_DATASETS:
    for m in GRAPH_MODELS:
        a = indom[(indom.train_ds == ds) & (indom.model == m)]
        o = oracle[(oracle.train_ds == ds) & (oracle.model == m)]
        if a.empty or o.empty:
            continue
        rows.append({"Dataset": ds, "Model": LABELS[m],
                     "Estimated anchor MEE (mm)": fmt_mean_sd(a.groupby("seed").err_mm.mean()),
                     "Ground-truth anchor MEE (mm)": fmt_mean_sd(o.groupby("seed").err_mm.mean())})
if rows:
    write_table(pd.DataFrame(rows), "table_oracle_anchor",
                "Effect of centring the graph on the model's own estimate vs the ground truth.", "tab:oracle",
                "Ground-truth anchoring is a reference only: it is not available at test time.")

save_json(summary, C.RESULTS_DIR / "main_summary.json")
print("\nDone.")
