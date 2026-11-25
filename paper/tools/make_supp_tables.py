#!/usr/bin/env python
"""Supplementary Tables S5, S7, S8 and S12 as LaTeX, generated from paper/figure_data (no typed numbers).

Inputs (paper/figure_data, checksums in MANIFEST.sha256):
  transfer_strength.csv, single_methods.csv   Tables S5 and S7: selection score at each task's tuned strength (columns best_*; the
                                              tuned strength is the fitted strength with the highest selection score on that task,
                                              over the 10-dimension grid for Harmony, Scanorama and sysVI), one row per method
  single_methods.csv                          Table S8: selection score of the three default-size settings
  fig_scores_points.csv                       cross-check: the tuned scores equal the scores plotted in Figure 3 (check_fig_scores)
Outputs: paper/supp/tableS5.tex (unconditioned decoder), tableS7.tex (batch-conditioned decoder), tableS8.tex, tableS12.tex,
         paper/figure_data/simulation_tuned.csv (simulation scores from transfer_strength.csv and single_methods.csv).
Run from the repository root: python paper/tools/make_supp_tables.py
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # .../paper
DATA, OUT = ROOT / "figure_data", ROOT / "supp"
PEN = ["discriminator", "reference", "pooled", "barycenter", "mmd", "sinkhorn"]
PEN_LABEL = {"discriminator": "JS discriminator", "reference": "Reference critic", "pooled": "Pooled critic",
             "barycenter": "Barycenter critic", "mmd": "MMD", "sinkhorn": "Sinkhorn"}
SIMS = ["sim1", "sim2"]
DEC_LABEL = {1: "batch-conditioned", 0: "unconditioned"}
REAL = ["pancreas", "lung", "immune", "atac_small", "atac_large", "immune_hum_mou"]
TASK_LABEL = {"pancreas": "Pancreas", "lung": "Lung", "immune": "Immune", "atac_small": "ATAC small",
              "atac_large": "ATAC large", "immune_hum_mou": "Human--mouse immune", "sim1": "Simulation 1",
              "sim2": "Simulation 2"}
TOOLS = [("harmony", "Harmony"), ("scanorama", "Scanorama"), ("sysvi", "sysVI")]
REF = {1: "Conditioned scVI", 0: "Unconditioned scVI"}


def f3(x):
    return f"{x:.3f}"


def fr(x):  # ranks are integers or averages of tied integers (used by make_replication.py)
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.1f}"


def lam_str(x):
    return "0" if x == 0 else (f"{int(x):,}".replace(",", "{,}") if x >= 1000 else f"{x:g}")


def signed(x):
    value = f"{x:+.3f}"
    return "$0.000$" if value in ("-0.000", "+0.000") else f"${value}$"


def read(name):
    df = pd.read_csv(DATA / name, float_precision="round_trip")
    assert len(df), name
    return df


def method_rows(cond, tr, sm):
    """Yield each table label, its task-indexed source rows and the source column prefix."""
    singles = {REF[cond]: "none|0|10", "scANVI (labels)": "scanvi|0|10", "PCA (uncorrected)": "pca|0|10"}
    if cond == 1:
        singles["scvi-tools adversary"] = "scvi_adv|0|10"
    families = {label: fam for fam, label in [(p, PEN_LABEL[p]) for p in PEN] + TOOLS}
    for label in ORDER:
        if label in singles:
            rows = sm[(sm.cond == cond) & (sm.name == singles[label])]
            yield label, rows.set_index("task", verify_integrity=True), ""
        elif label in families:
            rows = tr[(tr.cond == cond) & (tr.family == families[label])]
            yield label, rows.set_index("task", verify_integrity=True), "best_"


def tuned_cells(cond):
    """Tuned scores by real task and the number above scVI with the same decoder."""
    cells, cnt = {}, {}
    for label, rows, prefix in method_rows(cond, read("transfer_strength.csv"), read("single_methods.csv")):
        g = rows.loc[REAL]
        cells[label] = {t: f3(g.loc[t, prefix + "S"]) for t in REAL}
        cnt[label] = int((g[prefix + "S_minus_plain_scvi"] > 0).sum())
    return cells, cnt


ORDER = ([REF[1], REF[0], "scvi-tools adversary"] + [PEN_LABEL[p] for p in PEN] + ["Harmony", "Scanorama", "sysVI", "scANVI (labels)", "PCA (uncorrected)"])


def tabular(cond):
    cells, cnt = tuned_cells(cond)
    out = [r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l" + "c" * len(REAL) + r"c@{}}", r"\toprule",
           "Method & " + " & ".join(TASK_LABEL[t] for t in REAL) + f" & Above {REF[cond][0].lower()}{REF[cond][1:]}" + r" \\", r"\midrule"]
    for m in (x for x in ORDER if x in cells):
        if m in ("Harmony", "scANVI (labels)", PEN_LABEL["discriminator"]):
            out.append(r"\midrule")
        extra = "" if m == REF[cond] else f" & {cnt[m]}"
        out.append(m + " & " + " & ".join(cells[m][t] for t in REAL) + extra + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out), cells


CAP_COND = (r"Selection scores at each task's tuned strength with the batch-conditioned decoder. The selection score is $0.4B+0.6C$, averaged over three seeds. "
            r"For each penalty, the tuned strength is the fitted strength with the highest selection score on that task. Harmony, Scanorama and sysVI are tuned in the same way over their own grids at 10 dimensions. "
            r"scANVI and PCA have one primary setting and the scvi-tools adversary has one fixed setting. scANVI uses cell-type labels. The last column counts the real tasks on which the method exceeds conditioned scVI. "
            r"Supplementary Notes 6 and 7 describe the tuned strengths and the baseline settings; Supplementary Table S5 gives the unconditioned comparison.")
CAP_UNCOND = (r"Selection scores at each task's tuned strength with the unconditioned decoder, corresponding to Supplementary Table~\ref{tab:4}. "
              r"The selection score is $0.4B+0.6C$, averaged over three seeds, and the tuned strength is the fitted strength with the highest selection score on that task. "
              r"Unconditioned scVI receives no batch information. scANVI, sysVI, Harmony, Scanorama and PCA were not run with the two decoders, so their scores repeat Supplementary Table~\ref{tab:4}. "
              r"The scvi-tools adversary, run with the batch-conditioned decoder only, is not shown. The last column counts the real tasks on which the method exceeds unconditioned scVI. "
              r"Supplementary Notes 6 and 7 describe the tuned strengths and the baseline settings.")


def make_table(cond):
    a, _ = tabular(cond)
    name, num, label, cap = ("tableS7.tex", "S7", "tab:4", CAP_COND) if cond == 1 else ("tableS5.tex", "S5", "tab:s7", CAP_UNCOND)
    tex = [r"% generated by paper/tools/make_supp_tables.py; do not edit",
           r"\begin{table}[t]", r"\centering\scriptsize\renewcommand{\tablename}{Supplementary Table}" + rf"\renewcommand{{\thetable}}{{{num}}}%",
           rf"\caption{{{cap}}}\label{{{label}}}", a, r"\end{table}"]
    (OUT / name).write_text("\n".join(tex) + "\n")
    return a


SENSITIVITY = [("harmony|2|50", "Harmony, 50 principal components"), ("scanorama|20|100", "Scanorama, 100 dimensions"),
               ("pca|0|50", "PCA, 50 components")]


def make_s8():
    """Selection scores of the three settings at each tool's default size (Supplementary Note 7), which are not tuned,
    beside conditioned scVI."""
    sm = read("single_methods.csv")
    sm = sm[(sm.cond == 1) & sm.task.isin(REAL)].set_index(["name", "task"])
    rows, above = [], {}
    for name, label in [("none|0|10", "Conditioned scVI")] + SENSITIVITY:
        g = sm.loc[name].loc[REAL]
        above[name] = int((g.S_minus_plain_scvi > 0).sum())
        n = "--" if name == "none|0|10" else str(above[name])
        rows.append(f"{label} & " + " & ".join(f3(x) for x in g.S) + f" & {n} \\\\")
    cap = (r"Selection scores at standard tools' default embedding sizes: Harmony with $\theta=2$ on 50 principal components, Scanorama with 20 neighbours at 100 dimensions and PCA with 50 components. "
           r"Each uses one run, beside mean conditioned scVI over three seeds. These default-size settings are not tuned and are not in the 10-dimension rows of Supplementary Table~\ref{tab:4}. "
           r"The last column counts real tasks exceeding conditioned scVI (Supplementary Note 7).")
    tex = [r"% generated by paper/tools/make_supp_tables.py; do not edit",
           r"\begin{table}[t]", r"\centering\scriptsize\renewcommand{\tablename}{Supplementary Table}\renewcommand{\thetable}{S8}%",
           rf"\caption{{{cap}}}\label{{tab:s15}}", r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{@{}l" + "c" * len(REAL) + r"c@{}}", r"\toprule",
           "Setting & " + " & ".join(TASK_LABEL[t] for t in REAL) + r" & Above conditioned scVI \\", r"\midrule", *rows,
           r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tableS8.tex").write_text("\n".join(tex) + "\n")
    return above


CAP_SIM = (r"Simulated tasks at each task's tuned strength. B and C are the batch and biology scores and S is the selection score "
           r"$0.4B+0.6C$, averaged over three seeds; Gain is S minus that of scVI with the same decoder. For each penalty, the "
           r"tuned strength is the fitted strength with the highest selection score on that task, and Harmony, Scanorama and sysVI "
           r"are tuned in the same way over their own grids at 10 dimensions. Strength gives the penalty strength, the Harmony "
           r"diversity penalty, the number of Scanorama neighbours or the sysVI cycle-consistency weight. scANVI uses cell-type "
           r"labels. The scvi-tools adversary was run with the batch-conditioned decoder only. Supplementary Note 11 describes these results.")


def make_s12():
    tr, sm = read("transfer_strength.csv"), read("single_methods.csv")
    records = []
    tex = [r"% generated by paper/tools/make_supp_tables.py; do not edit", r"\begin{table}[t]",
           r"\centering\scriptsize\renewcommand{\tablename}{Supplementary Table}\renewcommand{\thetable}{S12}%",
           rf"\caption{{{CAP_SIM}}}\label{{tab:s12}}", r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{@{}l*{10}{r}@{}}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{5}}{{c}}{{{TASK_LABEL[t]}}}" for t in SIMS) + r" \\",
           r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
           "Method & " + " & ".join(["Strength & B & C & S & Gain"] * len(SIMS)) + r" \\"]
    for cond, part in [(1, "A"), (0, "B")]:
        tex += [r"\midrule", rf"\multicolumn{{11}}{{@{{}}l}}{{\textit{{Part {part}, {DEC_LABEL[cond]} decoder}}}} \\"]
        for label, rows, prefix in method_rows(cond, tr, sm):
            line = [label]
            for t in SIMS:
                row = rows.loc[t]
                setting = row.best_lam if prefix else None
                gain = None if label == REF[cond] else row[prefix + "S_minus_plain_scvi"]
                scores = [row[prefix + k] for k in ["B", "C", "S", "S_sd"]]
                records.append([t, cond, label, setting, *scores, gain])
                line.extend([lam_str(setting) if prefix else "--", *map(f3, scores[:3]),
                             "--" if gain is None else signed(gain)])
            tex.append(" & ".join(line) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
            "The three-seed average applies to scVI and the six penalties. The other methods use their available runs.",
            r"\end{table}"]
    df = pd.DataFrame(records, columns=["task", "cond", "method", "setting", "B", "C", "S", "S_sd", "S_minus_scvi"])
    df.sort_values("task", kind="stable").to_csv(DATA / "simulation_tuned.csv", index=False)
    (OUT / "tableS12.tex").write_text("\n".join(tex) + "\n")


def check_fig_scores():
    """The tuned scores of the tables must equal the scores plotted in Figure 3 (fig_scores_points.csv). Returns the number compared."""
    fp = read("fig_scores_points.csv")
    names = {PEN_LABEL[p]: PEN_LABEL[p].replace("Reference", "reference").replace("Pooled", "pooled").replace("Barycenter", "barycenter")
             for p in PEN}
    names.update({"Harmony": "Harmony, 10 dims (tuned)", "Scanorama": "Scanorama, 10 dims (tuned)", "sysVI": "sysVI, 10 dims (tuned)"})
    n = 0
    for cond, panel in ((1, "a"), (0, "b")):
        cells, _ = tuned_cells(cond)
        g = fp[fp.panel == panel]
        for label, fig_name in names.items():
            for t in REAL:
                v = g[(g.method == fig_name) & (g.task == t)].S
                if len(v) != 1:
                    continue  # a tool row that Figure 3 draws for one decoder only
                assert abs(float(cells[label][t]) - v.iloc[0]) < 5e-4, (cond, label, t, cells[label][t], v.iloc[0])
                n += 1
    assert n >= 60, n
    return n


if __name__ == "__main__":  # pragma: no cover  # command-line entry; the functions are tested
    argparse.ArgumentParser().parse_args()
    OUT.mkdir(exist_ok=True)
    print("tuned scores equal Figure 3 scores:", check_fig_scores(), "cells compared")
    make_table(1)
    make_table(0)
    print(make_s8())
    make_s12()
    print("wrote", OUT / "tableS5.tex", OUT / "tableS7.tex", OUT / "tableS8.tex", OUT / "tableS12.tex", DATA / "simulation_tuned.csv")
