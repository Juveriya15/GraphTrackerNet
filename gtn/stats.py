"""
Patient-level statistics (reviewer 1.8).

Frames of the same patient are not independent, so every test and every
confidence interval is computed on per-patient mean errors:
  1. average the error over a patient's frames (and over training seeds),
  2. bootstrap patients for 95% confidence intervals,
  3. Wilcoxon signed-rank test on paired patient means, Holm-corrected,
  4. rank-biserial correlation as effect size.
This replaces the frame-level tests whose p-values underflowed to 2.23e-308.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import config as C


def patient_means(df: pd.DataFrame, col: str = "err_mm") -> pd.Series:
    """Mean error per patient; if several seeds are present, per-seed patient means are averaged."""
    if "seed" in df:
        return df.groupby(["seed", "pid"])[col].mean().groupby("pid").mean()
    return df.groupby("pid")[col].mean()


def bootstrap_ci(values, n: int = None, level: float = None, seed: int = 0, stat=np.mean):
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    n = n or C.BOOTSTRAP_N
    level = level or C.CI_LEVEL
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.choice(values, len(values), replace=True)) for _ in range(n)])
    a = (1 - level) / 2
    return float(stat(values)), float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def paired_comparison(proposed: pd.Series, other: pd.Series) -> dict:
    """proposed / other: patient-mean errors indexed by pid. Positive difference = proposed is better."""
    common = proposed.index.intersection(other.index)
    a, b = proposed.loc[common].values, other.loc[common].values
    diff = b - a
    out = {"n_patients": len(common), "mean_diff": float(np.mean(diff)) if len(diff) else np.nan}
    _, lo, hi = bootstrap_ci(diff)
    out["diff_ci_low"], out["diff_ci_high"] = lo, hi
    nz = diff[diff != 0]
    if len(nz) >= 2:
        res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        out["wilcoxon_W"], out["p_value"] = float(res.statistic), float(res.pvalue)
        ranks = stats.rankdata(np.abs(nz))
        w_pos, w_neg = ranks[nz > 0].sum(), ranks[nz < 0].sum()
        out["rank_biserial"] = float((w_pos - w_neg) / (w_pos + w_neg))
    else:
        out["wilcoxon_W"] = out["p_value"] = out["rank_biserial"] = np.nan
    return out


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    m = np.sum(~np.isnan(p))
    adj = np.full_like(p, np.nan)
    running = 0.0
    for rank, i in enumerate(order):
        if np.isnan(p[i]):
            continue
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def format_p(p: float) -> str:
    if p is None or np.isnan(p):
        return "n/a"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"
