"""Compare sweep and replication selection scores at the same fitted strength.

Inputs: paper/figure_data/{metric_scores,replication_metric_scores}.csv and the two
X1 run lists at a475ea3 (for the planned and extension counts).
Outputs: replication_{scvi,cells,readings,pairs,headroom}.csv, replication_numbers.json
in paper/figure_data, and paper/supp/tableS10.tex and tableS11.tex.
Run from the repository root: python paper/tools/replication_tuned.py [--check]
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from make_supp_tables import DATA, OUT, DEC_LABEL, PEN, PEN_LABEL, REAL, REF, SIMS, TASK_LABEL, f3, fr, lam_str, signed
from replication_scores_extract import EXTENSION, RUN_LIST, run_list, write_outputs
from rescaled_score_check import BATCH, BIO, selection

PAIR = ["task", "cond"]
METHOD = PAIR + ["arm"]
CELL = METHOD + ["lam"]
SCORES = ["B", "C", "S"]
MEANS = ["n_sweep", "n_rep"] + [k + suffix for suffix in ["_sweep", "_rep"] for k in SCORES] + ["diff"]
TASKS = REAL + SIMS
SORT_ORDER = {k: {v: i for i, v in enumerate(values)} for k, values in
              [("task", TASKS), ("cond", [1, 0]), ("arm", ["none"] + PEN)]}

# The immune tasks overlap, as do the ATAC tasks. Each simulation has its own data.
FAMILY = {"pancreas": "pancreas", "lung": "lung", "immune": "immune", "immune_hum_mou": "immune",
          "atac_small": "atac", "atac_large": "atac", "sim1": "sim1", "sim2": "sim2"}


def family_groups(tasks):
    missing = sorted(set(tasks) - set(FAMILY))
    assert not missing, f"tasks without a family: {missing}"
    return [FAMILY[t] for t in tasks]


def sign_flip_p(values, groups):
    """Count sign patterns whose mean reaches the observed mean, flipping each group together."""
    sums = pd.Series(list(values)).groupby(list(groups)).sum().to_numpy()
    obs = sums.sum()
    hits = sum(sum(s * x for s, x in zip(signs, sums)) >= obs - 1e-12 for signs in itertools.product((1, -1), repeat=len(sums)))
    return int(hits), 2 ** len(sums)


def seed_means(df, seeds):
    """Require exactly one score per expected seed in each fitted cell."""
    assert df[CELL + ["seed"]].notna().all().all() and df.seed.isin(seeds).all(), "missing fit key or unexpected seed"
    assert df.task.isin(TASKS).all() and df.cond.isin([0, 1]).all(), "unknown task or decoder"
    assert ((df.arm.eq("none") & df.lam.eq(0)) | (df.arm.isin(PEN) & df.lam.gt(0))).all(), "unexpected arm or strength"
    df = df.assign(B=df[BATCH].mean(axis=1), C=df[BIO].mean(axis=1), S=selection(df))
    assert np.isfinite(df[SCORES]).all().all(), "fit lacks a finite batch, biology or selection score"
    df = df.sort_values(CELL + ["seed"], key=lambda x: x.map(SORT_ORDER[x.name]) if x.name in SORT_ORDER else x)
    g = df.groupby(CELL, sort=False)
    bad = (g.size() != len(seeds)) | (g.seed.nunique() != len(seeds))
    assert not bad.any(), f"expected one fit per seed {list(seeds)} in cells {bad[bad].index.tolist()}"
    return g[SCORES].mean().assign(n=g.size()).reset_index()


def compare(sweep, rep):
    s = seed_means(sweep, range(100, 103))
    r = seed_means(rep, range(5))
    all_cells = r.merge(s, on=CELL, how="left", validate="one_to_one", suffixes=("_rep", "_sweep"))
    assert all_cells.n_sweep.notna().all(), "replicated strength missing from sweep"
    all_cells["diff"] = all_cells.S_rep - all_cells.S_sweep
    plain = all_cells.loc[all_cells.arm == "none", PAIR + MEANS]
    assert len(plain) == len(TASKS) * 2, "missing scVI task or decoder"

    grid = s[s.lam > 0]
    methods = grid.groupby(METHOD, sort=False)
    winners = grid.loc[methods.S.idxmax(), CELL]
    assert len(winners) == len(plain) * len(PEN), "incomplete sweep penalty grid"
    cells = all_cells[all_cells.lam > 0].merge(winners.assign(tuned=True), on=CELL, how="left", validate="one_to_one")
    cells["tuned"] = cells.tuned.eq(True)
    cells = cells.merge(plain[PAIR + ["S_sweep", "S_rep"]], on=PAIR, suffixes=("", "_scvi"), validate="many_to_one")
    for k in ["sweep", "rep"]:
        cells["gain_" + k] = cells["S_" + k] - cells["S_" + k + "_scvi"]
    cells = cells[CELL + MEANS + ["gain_sweep", "gain_rep", "tuned"]]

    # Each group is already in ascending strength order, so idxmax takes the smaller strength in a tie.
    groups = cells.groupby(METHOD, sort=False)
    readings = cells.loc[groups.S_sweep.idxmax(), CELL + ["S_sweep", "S_rep", "diff", "tuned"]].rename(columns={"lam": "lam_read"})
    strengths = groups.lam.agg(lambda xs: ";".join(f"{x:g}" for x in xs)).rename("strengths")
    readings = readings.join(strengths, on=METHOD)
    by_pair = readings.groupby(PAIR, sort=False)
    assert by_pair.size().eq(len(PEN)).all(), "missing replicated penalty in a ranked pair"
    for k in ["sweep", "rep"]:
        readings["rank_" + k] = by_pair["S_" + k].rank(ascending=False)
    readings = readings[METHOD + ["strengths", "lam_read", "S_sweep", "S_rep", "diff", "rank_sweep", "rank_rep", "tuned"]]
    pairs = []
    for (task, cond), rows in by_pair:
        tau = kendalltau(rows.S_sweep, rows.S_rep, variant="b").statistic
        assert np.isfinite(tau), f"undefined tau for {task}, decoder {cond}"
        pairs.append([task, cond, tau, rows.loc[rows.S_sweep.idxmax(), "arm"], rows.loc[rows.S_rep.idxmax(), "arm"]])
    pairs = pd.DataFrame(pairs, columns=PAIR + ["tau_b", "top_sweep", "top_rep"])
    pairs = pairs.merge(plain[PAIR + ["S_sweep", "S_rep"]].rename(columns={"S_sweep": "scvi_S_sweep", "S_rep": "scvi_S_rep"}),
                        on=PAIR, validate="one_to_one")

    weakest = methods.B.max().groupby(PAIR, sort=False).min().rename("B_weakest_max")
    head = plain[PAIR + ["B_sweep"]].rename(columns={"B_sweep": "B_scvi_sweep"}).join(weakest, on=PAIR)
    head["headroom"] = head.B_weakest_max - head.B_scvi_sweep
    head["penalty_fits_replicated"] = pd.MultiIndex.from_frame(head[PAIR]).isin(pd.MultiIndex.from_frame(pairs[PAIR]))
    assert head.penalty_fits_replicated.eq(head.headroom >= 0.02).all(), "replication coverage disagrees with sweep headroom"
    return plain, cells, readings, pairs, head, len(winners)


def numbers(rep, plain, cells, readings, pairs, n_tuned):
    full, ext = run_list(RUN_LIST), run_list(EXTENSION)
    assert full.tag.is_unique and ext.tag.is_unique and set(ext.tag) <= set(full.tag) == set(rep.tag), "run list tag mismatch"
    tuned, other = cells[cells.tuned], cells[~cells.tuned]
    delta = cells["diff"]
    values = {
        "n_fits": (len(rep), "Replication fits"),
        "n_fits_planned": (len(full) - len(ext), "Fits in the run list before extension"),
        "n_fits_extension": (len(ext), "Fits in the extension run list"),
        "n_penalty_fits": ((rep.arm != "none").sum(), "Replication fits with a penalty"),
        "n_scvi_fits": ((rep.arm == "none").sum(), "Replication scVI fits"),
        "n_cells": (len(cells), "Replicated penalty strengths across tasks and decoders"),
        "n_pairs": (len(pairs), "Task and decoder pairs with penalty replication fits"),
        "cell_diff_mean": (delta.mean(), "Mean new score minus sweep score across replicated strengths"),
        "cell_diff_median_abs": (delta.abs().median(), "Median absolute score difference across replicated strengths"),
        "cell_diff_max_abs": (delta.abs().max(), "Maximum absolute score difference across replicated strengths"),
        "n_gain_sign_kept": (np.sign(cells.gain_sweep).eq(np.sign(cells.gain_rep)).sum(), "Replicated strengths retaining the sign of the gain over scVI"),
        "n_tuned_cells": (n_tuned, "Task, decoder and penalty combinations tuned on the full sweep"),
        "n_tuned_replicated": (len(tuned), "Tuned strengths that were replicated"),
        "tuned_diff_mean": (tuned["diff"].mean(), "Mean new minus sweep score at replicated tuned strengths"),
        "tuned_diff_min": (tuned["diff"].min(), "Minimum new minus sweep score at replicated tuned strengths"),
        "tuned_diff_max": (tuned["diff"].max(), "Maximum new minus sweep score at replicated tuned strengths"),
        "n_tuned_diff_negative": ((tuned["diff"] < 0).sum(), "Replicated tuned strengths with lower new scores"),
        "n_other_cells": (len(other), "Replicated strengths other than the tuned strength"),
        "other_diff_mean": (other["diff"].mean(), "Mean new minus sweep score at the other strengths"),
        "n_other_diff_negative": ((other["diff"] < 0).sum(), "Other replicated strengths with lower new scores"),
        "tuned_gain_sweep_mean": (tuned.gain_sweep.mean(), "Mean sweep gain over scVI at replicated tuned strengths"),
        "tuned_gain_rep_mean": (tuned.gain_rep.mean(), "Mean new gain over scVI at replicated tuned strengths"),
        "n_tuned_gain_positive_sweep": ((tuned.gain_sweep > 0).sum(), "Replicated tuned strengths above scVI on sweep seeds"),
        "n_tuned_gain_positive_rep": ((tuned.gain_rep > 0).sum(), "Replicated tuned strengths above scVI on new seeds"),
        "scvi_diff_min": (plain["diff"].min(), "Minimum new minus sweep scVI score"),
        "scvi_diff_max": (plain["diff"].max(), "Maximum new minus sweep scVI score"),
        "tau_mean": (pairs.tau_b.mean(), "Mean Kendall tau-b over ranked pairs"),
        "tau_min": (pairs.tau_b.min(), "Minimum Kendall tau-b over ranked pairs"),
        "tau_max": (pairs.tau_b.max(), "Maximum Kendall tau-b over ranked pairs"),
        "n_tau_positive": ((pairs.tau_b > 0).sum(), "Pairs with positive Kendall tau-b"),
        "n_top_same": (pairs.top_sweep.eq(pairs.top_rep).sum(), "Pairs retaining the highest-scoring penalty"),
    }
    families = family_groups(pairs.task)
    for name, groups in [("pair", range(len(pairs))), ("task", pairs.task), ("family", families)]:
        hits, total = sign_flip_p(pairs.tau_b, groups)
        values.update({f"p_{name}": (hits / total, f"One-sided sign-flip probability, grouped by {name}"),
                       f"p_{name}_hits": (hits, f"Patterns reaching the observed mean, grouped by {name}"),
                       f"p_{name}_patterns": (total, f"Sign patterns grouped by {name}")})
    values["n_families"] = (len(set(families)), "Task families among the ranked pairs")

    gaps = []
    for _, group in readings.groupby(PAIR):
        for a, b in itertools.combinations(group.itertuples(), 2):
            gaps.append((a.S_sweep - b.S_sweep, a.S_rep - b.S_rep))
    sweep_gap, rep_gap = np.array(gaps).T
    kept = np.sign(sweep_gap) == np.sign(rep_gap)
    large, near = abs(sweep_gap) >= 0.04, abs(sweep_gap) < 0.02
    values.update({
        "n_gaps": (len(gaps), "Within-pair comparisons of two penalties at their read strengths"),
        "n_gaps_sign_kept": (kept.sum(), "Comparisons retaining the sign of the sweep difference"),
        "n_large_gaps": (large.sum(), "Sweep differences of at least 0.04 in absolute value"),
        "n_large_gaps_kept": ((large & kept).sum(), "Large differences retaining their sign"),
        "n_near_ties": (near.sum(), "Sweep differences below 0.02 in absolute value"),
        "n_near_ties_within": ((near & (abs(rep_gap) <= 0.04)).sum(), "Near-ties with new differences at most 0.04 in absolute value"),
    })
    for cond, name in [(1, "conditioned"), (0, "unconditioned")]:
        group = readings[readings.task.isin(REAL) & readings.cond.eq(cond)]
        ranks = group.groupby("arm")[["rank_sweep", "rank_rep"]].mean()
        ranks.columns = ["sweep", "rep"]
        values["mean_rank_" + name] = ({"n_tasks": group.task.nunique(), **ranks.loc[PEN].to_dict("index")},
                                       f"Mean penalty ranks across real tasks with the {name} decoder")
    return {key: {"description": description, "value": value.item() if isinstance(value, np.generic) else value}
            for key, (value, description) in values.items()}


CAP10 = (r"Replication across training seeds at the strengths that the replication fits cover. Selection score $0.4B+0.6C$ with "
         r"seeds 0--4 (new) and sweep seeds 100--102 (sweep), at the same task, decoder, penalty and strength. Strengths replicated "
         r"lists every strength fitted with the new seeds; Strength read is the replicated strength with the higher sweep score, "
         r"which is also the strength used for the ranks. $^\dagger$ marks the task's tuned strength. Rank is the rank of the six "
         r"penalties on the new seeds, with the sweep rank in parentheses; ties share average ranks. Block headings give the selection "
         r"score of scVI with the same decoder and Kendall's $\tau_b$ between the sweep and new scores of the six penalties. "
         r"Supplementary Note 10 describes the design.")
CAP11 = (r"Selection score at the tuned strength on new training seeds, for the 20 task, decoder and penalty combinations whose tuned "
         r"strength was among the replicated strengths. Tuned strengths are the sweep strengths with the highest selection score "
         r"(Supplementary Table~\ref{tab:4}). S sweep averages seeds 100--102 and S new averages seeds 0--4; Difference is S new "
         r"minus S sweep. Gain is the score minus that of scVI with the same decoder, on the same seeds.")
GENERATED = "% generated by paper/tools/replication_tuned.py; do not edit"


def table_s10(readings, pairs):
    tex = [GENERATED, r"{\scriptsize\renewcommand{\tablename}{Supplementary Table}\renewcommand{\thetable}{S10}%",
           r"\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{@{}lllrrrr@{}}", rf"\caption{{{CAP10}}}\label{{tab:s10}}\\",
           r"\toprule Penalty & Strengths replicated & Strength read & S sweep & S new & Difference & Rank new (sweep) \\"]
    for p in pairs.itertuples():
        heading = (f"{TASK_LABEL[p.task]}, {DEC_LABEL[p.cond]} decoder; {REF[p.cond]} S {f3(p.scvi_S_sweep)} (sweep), "
                   rf"{f3(p.scvi_S_rep)} (new); $\tau_b={f3(p.tau_b)}$")
        tex += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{heading}}}}} \\"]
        for r in readings[(readings.task == p.task) & (readings.cond == p.cond)].itertuples():
            strengths = ", ".join(lam_str(float(x)) for x in r.strengths.split(";"))
            read = lam_str(r.lam_read) + (r"$^\dagger$" if r.tuned else "")
            tex.append(rf"{PEN_LABEL[r.arm]} & {strengths} & {read} & {f3(r.S_sweep)} & {f3(r.S_rep)} & "
                       rf"{signed(r.diff)} & {fr(r.rank_rep)} ({fr(r.rank_sweep)}) \\")
    return "\n".join(tex + [r"\bottomrule", r"\end{longtable}}"]) + "\n"


def table_s11(tuned):
    assert len(tuned) == 20, "tuned row count differs from the Table S11 caption"
    tex = [GENERATED, r"\begin{table}[t]",
           r"\centering\scriptsize\renewcommand{\tablename}{Supplementary Table}\renewcommand{\thetable}{S11}%",
           rf"\caption{{{CAP11}}}\label{{tab:s11}}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lllrrrrrr@{}}",
           r"\toprule Task & Decoder & Penalty & Strength & S sweep & S new & Difference & Gain sweep & Gain new \\", r"\midrule"]
    for r in tuned.itertuples():
        tex.append(rf"{TASK_LABEL[r.task]} & {DEC_LABEL[r.cond]} & {PEN_LABEL[r.arm]} & {lam_str(r.lam)} & "
                   rf"{f3(r.S_sweep)} & {f3(r.S_rep)} & {signed(r.diff)} & {signed(r.gain_sweep)} & {signed(r.gain_rep)} \\")
    return "\n".join(tex + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    sweep = pd.read_csv(DATA / "metric_scores.csv", float_precision="round_trip")
    sweep = sweep[(sweep.experiment == "A1") & sweep.seed.isin(range(100, 103)) & sweep.arm.isin(["none"] + PEN)]
    rep = pd.read_csv(DATA / "replication_metric_scores.csv", float_precision="round_trip")
    plain, cells, readings, pairs, head, n_tuned = compare(sweep, rep)
    stats = numbers(rep, plain, cells, readings, pairs, n_tuned)
    frames = {"scvi": plain, "cells": cells, "readings": readings, "pairs": pairs, "headroom": head}
    outputs = {DATA / f"replication_{name}.csv": frame.to_csv(index=False) for name, frame in frames.items()}
    outputs[DATA / "replication_numbers.json"] = json.dumps(stats, indent=1, allow_nan=False) + "\n"
    outputs[OUT / "tableS10.tex"] = table_s10(readings, pairs)
    outputs[OUT / "tableS11.tex"] = table_s11(cells[cells.tuned])
    return write_outputs(outputs, args.check)


if __name__ == "__main__":  # pragma: no cover  # the tests call main directly
    raise SystemExit(main())
