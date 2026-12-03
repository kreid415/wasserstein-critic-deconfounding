#!/usr/bin/env python
"""Supplementary Tables S5, S7, S8 and S12 as LaTeX, generated from paper/figure_data (no typed numbers).

Inputs (paper/figure_data, checksums in MANIFEST.sha256):
  transfer_strength.csv, single_methods.csv   Tables S5 and S7: selection score at each task's tuned strength (columns best_*; the
                                              tuned strength is the fitted strength with the highest selection score on that task,
                                              over the 10-dimension grid for Harmony, Scanorama and sysVI), one row per method
  single_methods.csv                          Table S8: selection score of the three default-size settings
  fig_scores_points.csv                       cross-check: the tuned scores minus conditioned scVI's equal the differences plotted in Figure 6 (check_fig_scores)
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
TASKS = REAL + SIMS                                   # the columns of Tables S5, S7 and S8
TASK_LABEL = {"pancreas": "Pancreas", "lung": "Lung", "immune": "Immune", "atac_small": "ATAC small",
              "atac_large": "ATAC large", "immune_hum_mou": "Human--mouse immune", "sim1": "Simulation 1",
              "sim2": "Simulation 2"}
SHORT_LABEL = {**TASK_LABEL, "immune_hum_mou": "Hum.--mouse imm.", "sim1": "Sim.~1", "sim2": "Sim.~2"}  # Tables S5, S7, S8 (as in Table S15)
ABOVE = {1: r"\shortstack{Above\\cond.\ scVI}", 0: r"\shortstack{Above\\uncond.\ scVI}"}  # last-column header of Tables S5, S7, S8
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
    """Tuned scores by task and the number of tasks above scVI with the same decoder."""
    cells, cnt = {}, {}
    for label, rows, prefix in method_rows(cond, read("transfer_strength.csv"), read("single_methods.csv")):
        g = rows.loc[TASKS]
        cells[label] = {t: f3(g.loc[t, prefix + "S"]) for t in TASKS}
        cnt[label] = int((g[prefix + "S_minus_plain_scvi"] > 0).sum())
    return cells, cnt


ORDER = ([REF[1], REF[0], "scvi-tools adversary"] + [PEN_LABEL[p] for p in PEN] + ["Harmony", "Scanorama", "sysVI", "scANVI (labels)", "PCA (uncorrected)"])


def tabular(cond):
    cells, cnt = tuned_cells(cond)
    out = [r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l" + "c" * len(TASKS) + r"c@{}}", r"\toprule",
           "Method & " + " & ".join(SHORT_LABEL[t] for t in TASKS) + f" & {ABOVE[cond]}" + r" \\", r"\midrule"]
    for m in (x for x in ORDER if x in cells):
        if m in ("Harmony", "scANVI (labels)", PEN_LABEL["discriminator"]):
            out.append(r"\midrule")
        extra = "" if m == REF[cond] else f" & {cnt[m]}"
        out.append(m + " & " + " & ".join(cells[m][t] for t in TASKS) + extra + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out), cells


CAP_COND = (r"Selection scores with the batch-conditioned decoder (Supplementary Table S5 gives the unconditioned comparison). "
            r"For scVI and the six penalties, scores are three-seed means of $0.4B+0.6C$, where B and C are batch and biology scores. "
            r"Each penalty uses the strength with the highest mean selection score per task. Harmony, Scanorama and sysVI use the setting with the highest mean selection score on their own grids at 10 dimensions. "
            r"Label-trained scANVI and PCA use their primary settings and the scvi-tools adversary its fixed setting (Supplementary Notes 6 and 7). "
            r"The last column counts the tasks, out of eight, on which each method scores above conditioned scVI.")
CAP_UNCOND = (r"Selection scores with the unconditioned decoder (conditioned comparison in Supplementary Table~\ref{tab:4}). "
              r"For scVI and the six penalties, scores are three-seed means of $0.4B+0.6C$, where B and C are batch and biology scores. "
              r"Each penalty uses the strength with the highest mean selection score per task (Supplementary Note 6). "
              r"The scANVI, sysVI, Harmony, Scanorama and PCA rows repeat Supplementary Table~\ref{tab:4}. There is no scvi-tools adversary row (Supplementary Note 7). The last column counts the tasks, out of eight, on which each method scores above unconditioned scVI.")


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
    sm = sm[(sm.cond == 1) & sm.task.isin(TASKS)].set_index(["name", "task"])
    rows, above = [], {}
    for name, label in [("none|0|10", "Conditioned scVI")] + SENSITIVITY:
        g = sm.loc[name].loc[TASKS]
        above[name] = int((g.S_minus_plain_scvi > 0).sum())
        n = "--" if name == "none|0|10" else str(above[name])
        rows.append(f"{label} & " + " & ".join(f3(x) for x in g.S) + f" & {n} \\\\")
    cap = (r"Selection scores at fixed default sizes for Harmony ($\theta=2$, 50 principal components), Scanorama (20 neighbors, 100 dimensions) and PCA (50 components). "
           r"Each tool contributes one run and conditioned scVI a mean over three seeds. The last column counts the tasks, out of eight, on which the tool scores above conditioned scVI. "
           r"Supplementary Table~\ref{tab:4} gives the 10-dimension comparison (Supplementary Note 7).")
    tex = [r"% generated by paper/tools/make_supp_tables.py; do not edit",
           r"\begin{table}[t]", r"\centering\scriptsize\renewcommand{\tablename}{Supplementary Table}\renewcommand{\thetable}{S8}%",
           rf"\caption{{{cap}}}\label{{tab:s15}}", r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{@{}l" + "c" * len(TASKS) + r"c@{}}", r"\toprule",
           "Setting & " + " & ".join(SHORT_LABEL[t] for t in TASKS) + f" & {ABOVE[1]}" + r" \\", r"\midrule", *rows,
           r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tableS8.tex").write_text("\n".join(tex) + "\n")
    return above


CAP_SIM = (r"Scores by decoder on the simulated tasks (Supplementary Note 11). B and C denote batch and biology scores, S the selection score $0.4B+0.6C$, "
           r"and Gain the difference in S from scVI with the same decoder. Scores for scVI and the penalties average three seeds. "
           r"Strength gives the setting with the highest mean selection score per task for each penalty and for Harmony, Scanorama and sysVI at 10 dimensions. "
           r"For the tools it gives the diversity penalty, neighbor count and cycle-consistency weight, respectively. The scANVI rows use cell-type labels. The scvi-tools adversary appears in Part A only (Supplementary Note 7).")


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
    """The tuned scores of the tables (minus conditioned scVI's) must equal the differences plotted in Figure 6 (fig_scores_points.csv, column d;
    the table cells are rounded to three decimals). Returns the number compared."""
    fp = read("fig_scores_points.csv")
    names = {PEN_LABEL[p]: PEN_LABEL[p].replace("Reference", "reference").replace("Pooled", "pooled").replace("Barycenter", "barycenter")
             for p in PEN}
    names.update({"Harmony": "Harmony, 10 dims (tuned)", "Scanorama": "Scanorama, 10 dims (tuned)", "sysVI": "sysVI, 10 dims (tuned)"})
    ref = {t: float(tuned_cells(1)[0][REF[1]][t]) for t in TASKS}
    n = 0
    for cond in (1, 0):
        cells, _ = tuned_cells(cond)
        g = fp[fp.decoder == f"{DEC_LABEL[cond]} decoder"]
        for label, fig_name in names.items():
            for t in TASKS:
                v = g[(g.method == fig_name) & (g.task == t)].d
                if len(v) != 1:
                    continue  # a tool row that Figure 6 draws for one decoder only
                assert abs(float(cells[label][t]) - ref[t] - v.iloc[0]) < 1.01e-3, (cond, label, t, cells[label][t], v.iloc[0])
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
