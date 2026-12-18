"""Writes result tables as CSV and as LaTeX (booktabs) for the manuscript."""

from __future__ import annotations


import pandas as pd

import config as C


def _esc(s) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("±", r"$\pm$")]:
        s = s.replace(a, b)
    return s


def write_table(df: pd.DataFrame, name: str, caption: str = "", label: str = "", note: str = "") -> None:
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLE_DIR / f"{name}.csv", index=False)
    cols = list(df.columns)
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        rf"\caption{{{_esc(caption)}}}" if caption else "",
        rf"\label{{{label}}}" if label else "",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{" + "l" + "c" * (len(cols) - 1) + "}", r"\toprule",
        " & ".join(_esc(c) for c in cols) + r" \\", r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(_esc(v) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    if note:
        lines.append(rf"\par\smallskip\footnotesize {_esc(note)}")
    lines.append(r"\end{table}")
    (C.TABLE_DIR / f"{name}.tex").write_text("\n".join(l for l in lines if l) + "\n")
    print(f"  table: {C.TABLE_DIR / name}.csv/.tex")


def fmt_mean_sd(values, digits=2) -> str:
    s = pd.Series(values).dropna()
    if len(s) == 0:
        return "n/a"
    if len(s) == 1:
        return f"{s.iloc[0]:.{digits}f}"
    return f"{s.mean():.{digits}f} ± {s.std(ddof=1):.{digits}f}"


def fmt_ci(m, lo, hi, digits=2) -> str:
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"
