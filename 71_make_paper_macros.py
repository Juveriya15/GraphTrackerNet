"""
Step 71 - turn the results into LaTeX macros that the revised manuscript quotes.

Every number in the text of the manuscript (paper/manuscript_revised.tex, not
included in this repository) comes from a macro
written here (outputs/paper_macros.tex), so the paper always matches the
latest run and no number is typed by hand. Comparative words ("lower" /
"higher") and significance statements are generated from the data too.
A result that has not been produced yet is printed as a red [missing: ...]
marker in the PDF, so nothing unfinished can slip through.

Run after the experiment scripts (and again whenever results change):
    python 71_make_paper_macros.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import config as C
from gtn.engine import collect
from gtn.registry import ALL_MODELS, BASELINES, GRAPH_MODELS, LABELS, PROPOSED
from gtn.stats import bootstrap_ci, patient_means

DS_KEY = {"TRACKRAD": "Trk", "BraTS": "Brats"}
M_KEY = {"CNN": "Cnn", "ResNet18": "Resnet", "SwinUNETR": "Swin", "nnUNet": "Nnunet",
         "A_GNN": "ModelA", "B_CA": "ModelB", "C_NW": "ModelC", "D_Full": "Gtn"}
macros: dict[str, str] = {}


def put(name: str, value) -> None:
    assert re.fullmatch(r"[A-Za-z]+", name), name
    macros[name] = str(value)


def missing(what: str) -> str:
    return r"\textcolor{red}{\textbf{[missing: " + what.replace("_", r"\_") + "]}}"


def f2(x, d=2):
    return f"{x:.{d}f}"


def pm(s: pd.Series, d=2):
    s = s.dropna()
    if not len(s):
        return None
    return f"{s.mean():.{d}f}" if len(s) == 1 else f"{s.mean():.{d}f}~$\\pm$~{s.std(ddof=1):.{d}f}"


def read(p):
    p = C.RESULTS_DIR / p
    return pd.read_csv(p) if p.exists() else None


# ---------------------------------------------------------------------------
# Data audit and splits
# ---------------------------------------------------------------------------
for ds, k in DS_KEY.items():
    a = read(f"label_audit_{ds}.csv")
    if a is not None:
        tot, emp = int(a.n_frames_original.sum()), int(a.n_empty_original.sum())
        put(f"Audit{k}Patients", len(a))
        put(f"Audit{k}Frames", f"{tot:,}")
        put(f"Audit{k}Empty", f"{emp:,}")
        put(f"Audit{k}EmptyPct", f"{100 * emp / max(tot, 1):.1f}")
        put(f"Audit{k}TumourFrames", f"{int(a.n_tumour_frames.sum()):,}")
        put(f"Audit{k}NoMask", int((~a.has_mask_file.astype(bool)).sum()))
        put(f"Audit{k}Spacing", f"{a.spacing_x_mm.median():.2f}")
    sp = C.SPLITS_DIR / f"{ds}.json"
    if sp.exists():
        s = json.loads(sp.read_text())
        for part in ("train", "val", "test"):
            put(f"Split{k}{part.capitalize()}", len(s[part]))
        if "folds" in s:
            put(f"Split{k}Folds", s["cv_folds"])
            put(f"Split{k}Patients", len(s["all_patients"]))
            put(f"Split{k}FoldTrain", "--".join(str(x) for x in sorted({len(f["train"]) for f in s["folds"]})))
            put(f"Split{k}FoldTest", "--".join(str(x) for x in sorted({len(f["test"]) for f in s["folds"]})))
        put(f"Split{k}Excluded", len(s["excluded_too_few_tumour_frames"]))
        put(f"Split{k}FewShot", len(s["few_shot"]) if "few_shot" in s else len(s["folds"][0]["few_shot"]))

# ---------------------------------------------------------------------------
# Main results
# ---------------------------------------------------------------------------
per = read("main_metrics_per_seed.csv")
allp = collect("main")
indom = allp[allp.test_file == allp.train_ds] if len(allp) else allp
if per is not None:
    put("NSeeds", per.seed.nunique())
    for ds, k in DS_KEY.items():
        d = per[per.dataset == ds]
        if d.empty:
            continue
        for m, mk in M_KEY.items():
            x = d[d.model == m]
            if x.empty:
                continue
            put(f"Main{k}{mk}MEE", pm(x.MEE_mm))
            put(f"Main{k}{mk}MEEv", f2(x.MEE_mm.mean()))
            put(f"Main{k}{mk}Pninetyfive", pm(x.p95_mm))
            put(f"Main{k}{mk}Median", pm(x.median_mm))
            put(f"Main{k}{mk}Norm", f2(x.MEE.mean(), 4))
            dm = indom[(indom.train_ds == ds) & (indom.model == m)]
            if len(dm):
                mean, lo, hi = bootstrap_ci(patient_means(dm, "err_mm").values)
                put(f"Main{k}{mk}CI", f"{lo:.2f}--{hi:.2f}")
        n_fr = d[(d.model == d.model.iloc[0]) & (d.seed == d.seed.iloc[0])].n_frames.iloc[0]
        put(f"Main{k}TestFrames", f"{int(n_fr):,}")
        # best baseline and best model
        means = d.groupby("model").MEE_mm.mean()
        base = means[[b for b in BASELINES if b in means]]
        if len(base) and PROPOSED in means:
            bb = base.idxmin()
            put(f"BestBase{k}Name", LABELS[bb])
            put(f"BestBase{k}MEE", f2(base.min()))
            g = means[PROPOSED]
            rel = 100 * (base.min() - g) / base.min()
            put(f"Rel{k}", f"{abs(rel):.1f}")
            put(f"Cmp{k}", "lower than" if g < base.min() else "higher than")
            put(f"CmpVerb{k}", "reduced" if g < base.min() else "increased")
            best = means.idxmin()
            put(f"BestModel{k}", LABELS[best])
            put(f"Range{k}", f"{means.min():.2f}--{means.max():.2f}")
            put(f"GtnIsBest{k}", "achieved the lowest error of all models" if best == PROPOSED
                else f"was outperformed by {LABELS[best]}")
            # graph vs same-encoder CNN (contribution of the graph)
            if "CNN" in means:
                rc = 100 * (means["CNN"] - g) / means["CNN"]
                put(f"GraphGain{k}", f"{abs(rc):.1f}")
                put(f"GraphGainDir{k}", "reduced" if rc > 0 else "increased")

sig = read("significance_raw.csv")
if sig is not None:
    inv = {LABELS[m]: m for m in LABELS}
    for _, r in sig.iterrows():
        other = inv.get(r["Comparison"].split(" vs ", 1)[1])
        k = DS_KEY.get(r["Dataset"])
        if other is None or k is None:
            continue
        mk = M_KEY[other]
        p = r["_p_holm"]
        ptxt = "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"
        put(f"Sig{k}{mk}P", ptxt)
        put(f"Sig{k}{mk}R", r["Rank-biserial r"])
        put(f"Sig{k}{mk}Diff", r["Mean diff. (mm) [95% CI]"].replace("[", "(95\\% CI ").replace("]", ")"))
        word = "significant" if p < 0.05 else "not statistically significant"
        put(f"Sig{k}{mk}Word", word)
    # against best baseline
    for ds, k in DS_KEY.items():
        if f"BestBase{k}Name" in macros:
            bb = {LABELS[b]: b for b in BASELINES}[macros[f"BestBase{k}Name"]]
            for suffix in ("P", "R", "Diff", "Word"):
                key = f"Sig{k}{M_KEY[bb]}{suffix}"
                if key in macros:
                    put(f"SigBest{k}{suffix}", macros[key])

# forecasting
if len(indom):
    t = indom[(indom.train_ds == "TRACKRAD") & (indom.model == PROPOSED)]
    if len(t) and "fore_err_mm" in t and t.fore_err_mm.notna().any():
        per_seed = t.groupby("seed").agg(f=("fore_err_mm", "mean"), s=("static_err_mm", "mean"))
        put("ForeGtn", pm(per_seed.f))
        put("ForeStatic", pm(per_seed.s))
        put("ForeCmp", "lower than" if per_seed.f.mean() < per_seed.s.mean() else "higher than")
    # oracle anchor gap
    oracle = allp[allp.test_file == allp.train_ds + "_oracle"]
    for ds, k in DS_KEY.items():
        a = indom[(indom.train_ds == ds) & (indom.model == PROPOSED)]
        o = oracle[(oracle.train_ds == ds) & (oracle.model == PROPOSED)]
        if len(a) and len(o):
            put(f"Oracle{k}", pm(o.groupby("seed").err_mm.mean()))
            put(f"Anchor{k}", pm(a.groupby("seed").err_mm.mean()))
            ce = np.sqrt(((a.coarse_x - a.gt_x) * a.mm_x) ** 2 + ((a.coarse_y - a.gt_y) * a.mm_y) ** 2)
            put(f"CoarseErr{k}", pm(ce.groupby(a.seed).mean()))

# ---------------------------------------------------------------------------
# Ablations
# ---------------------------------------------------------------------------
ab = read("ablation_per_seed.csv")
if ab is not None:
    for ds, k in DS_KEY.items():
        d = ab[ab.dataset == ds]
        if d.empty:
            continue
        g = d.groupby(["group", "variant"]).MEE_mm.mean()
        base = g.get(("proposed", d[d.group == "proposed"].variant.iloc[0]))
        lay = g[g.index.get_level_values(0).isin(["layout", "proposed"])]
        bestv = lay.idxmin()[1]
        put(f"BestLayout{k}", "the proposed 4+8 configuration" if bestv.startswith("proposed") else bestv.replace("layout ", ""))
        put(f"LayoutRange{k}", f"{lay.min():.2f}--{lay.max():.2f}")
        put(f"Proposed{k}Abl", f2(base))
        overall = g.drop(("proposed", d[d.group == "proposed"].variant.iloc[0]), errors="ignore")
        if len(overall):
            better = overall[overall < base]
            put(f"NBetter{k}", len(better))
            put(f"NVariants{k}", len(overall))
            put(f"BestVariant{k}", overall.idxmin()[1].replace("_", " "))
            put(f"BestVariantMEE{k}", f2(overall.min()))
        for (grp, var), v in g.items():
            if grp == "depth":
                put(f"Depth{k}{['','One','','Three','Four'][int(var[0])]}", f2(v))
for m, mk in M_KEY.items():
    if m in GRAPH_MODELS and per is not None:
        for ds, k in DS_KEY.items():
            x = per[(per.dataset == ds) & (per.model == m)]
            if len(x):
                put(f"Abl{k}{mk}", pm(x.MEE_mm))

# ---------------------------------------------------------------------------
# Cross-dataset, external, efficiency, masking
# ---------------------------------------------------------------------------
cr = read("cross_per_seed.csv")
if cr is not None:
    for (setting, tr, te), d in cr[cr.model == PROPOSED].groupby(["setting", "train", "test"]):
        tag = {"zero-shot": "Zero", "strong augmentation": "Aug"}.get(setting, "Few")
        put(f"Cross{tag}{DS_KEY[tr]}To{DS_KEY[te]}", pm(d.MEE_mm))
ext = read("external_per_seed.csv")
if ext is not None:
    e = ext[(ext.model == PROPOSED) & (ext.role != "reference")]
    for i, (name, d) in enumerate(e.groupby("dataset")):
        key = re.sub(r"[^A-Za-z]", "", name)
        put(f"Ext{key}", pm(d.MEE_mm))
        put(f"Ext{key}Patients", int(d.n_patients.iloc[0]))
    for (name, m), d in ext[ext.role != "reference"].groupby(["dataset", "model"]):
        if m in M_KEY:
            put(f"Ext{re.sub(r'[^A-Za-z]', '', name)}{M_KEY[m]}", pm(d.MEE_mm))
eff = read("efficiency_raw.csv")
if eff is not None:
    lab2m = {LABELS[m]: m for m in ALL_MODELS}
    for _, r in eff.iterrows():
        m = lab2m.get(r["Model"])
        if m is None:
            continue
        mk = M_KEY[m]
        put(f"Params{mk}", r["Params total"])
        if "_GPU_ms" in r and not pd.isna(r.get("_GPU_ms")):
            put(f"Gpu{mk}", f2(r["_GPU_ms"]))
            put(f"GpuFps{mk}", f"{1000 / r['_GPU_ms']:.0f}")
        if "_CPU_ms" in r:
            put(f"Cpu{mk}", f2(r["_CPU_ms"]))
            put(f"CpuFps{mk}", f"{1000 / r['_CPU_ms']:.0f}")
    env = C.RESULTS_DIR / "efficiency_environment.json"
    if env.exists():
        e = json.loads(env.read_text())
        put("EffGpu", (e.get("gpu") or "no GPU").replace("_", " "))
    def _pv(x):
        x = str(x)
        return float(x[:-1]) * {"K": 1e3, "M": 1e6}[x[-1]] if x[-1] in "KM" else float(x)
    if "ParamsGtn" in macros and "ParamsNnunet" in macros:
        put("ParamRatioNnunet", f"{_pv(macros['ParamsNnunet']) / _pv(macros['ParamsGtn']):.0f}")
    if "CpuGtn" in macros and "CpuNnunet" in macros:
        put("CpuRatioNnunet", f"{float(macros['CpuNnunet']) / float(macros['CpuGtn']):.0f}")
nm = read("node_masking_per_seed.csv")
if nm is not None:
    for ds, k in DS_KEY.items():
        d = nm[(nm.dataset == ds) & (nm.model == PROPOSED)]
        for cond, tag in [("none", "None"), ("tumour nodes masked", "Tumour"), ("context nodes masked", "Context")]:
            x = d[d.condition == cond]
            if len(x):
                put(f"Mask{k}{tag}", pm(x.MEE_mm))

# TrackRAD tracking protocol (first-frame outline given, step 35)
tr = read("tracking_per_seed.csv")
if tr is not None:
    st = tr[tr.protocol == "static"]
    if len(st):
        put("TrkStatic", pm(st.MEE_mm))
    for m in GRAPH_MODELS:
        for proto, tag in [("first", "First"), ("track", "Track")]:
            x = tr[(tr.model == m) & (tr.protocol == proto)]
            if len(x):
                put(f"Trk{tag}{M_KEY[m]}", pm(x.MEE_mm))
ts = read("tracking_significance.csv")
if ts is not None:
    for _, r in ts.iterrows():
        tag = "First" if r.comparison.startswith("first") else "Track"
        put(f"Trk{tag}VsStaticDiff", f"{r.mean_diff:.2f} (95\\% CI {r.diff_ci_low:.2f}, {r.diff_ci_high:.2f})")
        put(f"Trk{tag}VsStaticP", "$p<0.001$" if r.p_holm < 0.001 else f"$p={r.p_holm:.3f}$")
        put(f"Trk{tag}VsStaticWord", "significant" if r.p_holm < 0.05 else "not statistically significant")
        put(f"Trk{tag}VsStaticCmp", "lower than" if r.mean_diff > 0 else "higher than")

put("ImgSize", C.IMG_SIZE)
put("Epochs", C.EPOCHS)
put("Patience", C.PATIENCE)
put("BootN", f"{C.BOOTSTRAP_N:,}")

# ---------------------------------------------------------------------------
# Write: every macro the paper uses is defined, missing ones print a red marker
# ---------------------------------------------------------------------------
paper = Path(__file__).resolve().parent / "paper" / "manuscript_revised.tex"
used = set(re.findall(r"\\R\{([A-Za-z]+)\}", paper.read_text())) if paper.exists() else set()
lines = ["% Generated by 71_make_paper_macros.py - do not edit by hand.",
         r"\makeatletter", r"\newcommand{\R}[1]{\@ifundefined{res@#1}{\resmissing{#1}}{\@nameuse{res@#1}}}",
         r"\makeatother"]
for k, v in sorted(macros.items()):
    lines.append(rf"\expandafter\def\csname res@{k}\endcsname{{{v}}}")
missing_now = sorted(u for u in used if u not in macros)
out = C.WORK_ROOT / "paper_macros.tex"
out.write_text("\n".join(lines) + "\n")
print(f"{len(macros)} macros written to {out}")
if missing_now:
    print(f"{len(missing_now)} macros used in the paper are not available yet (shown in red in the PDF):")
    print("  " + ", ".join(missing_now))
