#!/usr/bin/env python
"""Every count and median of the paper over all eight tasks (the to-do pass), the tables behind them and the numbers ledger.

Run from the repository root with no arguments:  python paper/tools/todo_numbers.py
Reads paper/figure_data/{metric_scores,degenerate_embeddings,fit_times,reference_batch_coverage}.csv and the sweep tables
paper/figure_data*/curves.csv. Writes, deterministically,
  figure_data{,_ruleb}/tuned_gain_seed_noise.csv, tuned_pairwise_penalty_gaps.csv   (seed_noise_tuned.py)
  figure_data{,_ruleb}/rescaled_score_check.csv, rescaled_score_check_summary.csv    (rescaled_score_check.py)
  figure_data{,_ruleb}/fig5_reach_check.csv                                           (fig5_reach_check.py, reads curves.csv)
  figure_data{,_ruleb}/fig_scores_points.csv, fig4_points.csv, fig5_strong_points.csv (the values of Figures 6, 4 and 5; the figure scripts write the same bytes)
  figure_data{,_ruleb}/strong_seed_omitted.csv                                        (leave-one-seed-out of the strong-settings comparison)
  figure_data/training_time.csv, training_time_table.csv                              (median fit time per method and task)
  paper/todo_numbers.csv                                                              (name, value, source, selector; value is unrounded)
`figure_data_ruleb` is the same analysis with the two isolated-label metrics omitted from the biology score on every task (no_isolated).
Scopes of the ledger names: none = eight tasks; `six.` = the six non-simulated tasks; `isolated_omitted.` = eight tasks, no_isolated.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import fig5_reach_check
import rescaled_score_check
import seed_noise_tuned
import todo_selection as ts

ROOT = Path(__file__).resolve().parents[2]
FD, FDB = ROOT / "paper" / "figure_data", ROOT / "paper" / "figure_data_ruleb"
LEDGER = ROOT / "paper" / "todo_numbers.csv"
REQUIRED = Path(__file__).with_name("todo_required_names.txt")
TIME_METHODS = ts.PENALTIES + ["scvi_adv", "sysvi", "scanvi"]
TIME_LABEL = {**ts.PEN_LABEL, "none": "conditioned scVI", "scvi_adv": "scvi-tools adversary", "sysvi": "sysVI", "scanvi": "scANVI"}
WEAK = ["barycenter", "mmd", "sinkhorn"]
SCOPES = [("", ts.TASKS, "eight tasks"),
          ("six.", ts.SIX, "the six non-simulated tasks"),
          ("isolated_omitted.", ts.TASKS, "eight tasks, biology score without the two isolated-label metrics (rule no_isolated; tuning redone)")]


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def write_tables(rule, out, fits):
    """The tables of one rule into folder `out`; returns the selections of the rule."""
    seed_noise_tuned.main(FD, out, rule)
    rescaled_score_check.main(FD, out, rule)
    fig5_reach_check.main(out)
    sel = ts.selections(ts.seed_means(fits))
    ts.score_points(sel).to_csv(out / "fig_scores_points.csv", index=False)
    ts.placement_points(sel).to_csv(out / "fig4_points.csv", index=False)
    cv = pd.read_csv(out / "curves.csv")
    strong = ts.strong_points(cv[(cv.cond == 1) & cv.task.isin(ts.TASKS)])
    strong.to_csv(out / "fig5_strong_points.csv", index=False)
    ts.seed_omitted(fits).to_csv(out / "strong_seed_omitted.csv", index=False)
    # the sweep analysis's curves must agree with the fits for the three strong penalties (sinkhorn on sim2 is not among them)
    full = ts.strong_reading(ts.strong_curves(fits))
    mine = full[full.arm.isin(ts.STRONG)].set_index(["task", "arm"]).cost
    theirs = strong[strong.panel == "b"].set_index(["task", "arm"]).value
    assert (mine.reindex(theirs.index) - theirs).abs().max() < 1e-9, f"{out.name}/curves.csv disagrees with metric_scores.csv"
    return sel


def training_times(ft, scored_tags):
    """Median fit seconds per method and task: penalties and conditioned scVI on their conditioned-decoder fits (all strengths and
    seeds); the scvi-tools adversary, sysVI and scANVI on all their fits; ratio = median / conditioned scVI's median on the task."""
    if set(ft.tag) != set(scored_tags) or ft.tag.duplicated().any():
        raise ValueError("fit_times.csv must hold exactly the fits used, once each")
    if ft.fit_seconds.isna().any() or not (ft.fit_seconds > 0).all():
        raise ValueError("a fit has no positive fit time")
    rows = []
    for t in ts.TASKS:
        x = ft[ft.task == t]
        base = x[(x.arm == "none") & (x.cond == 1)].fit_seconds.median()
        for m in TIME_METHODS + ["none"]:
            y = x[(x.arm == m) & ((x.cond == 1) | (m in ("scvi_adv", "sysvi", "scanvi")))]
            if y.empty or not np.isfinite(base):
                raise ValueError(f"{t}: no fit times for {m}")
            rows.append(dict(method=m, task=t, n_fits=len(y), median_seconds=y.fit_seconds.median(), ratio=y.fit_seconds.median() / base))
    return pd.DataFrame(rows)


def time_table(tt):
    """training_time_table.csv: one row per method (conditioned scVI first), per task the median minutes (1 decimal) and the ratio (2 decimals)."""
    out = pd.DataFrame({"method": [TIME_LABEL[m] for m in ["none"] + TIME_METHODS]})
    for t in ts.PAPER_ORDER:
        x = tt[tt.task == t].set_index("method").loc[["none"] + TIME_METHODS]
        out[f"{t}_minutes"] = [f"{s / 60:.1f}" for s in x.median_seconds]
        out[f"{t}_ratio"] = [f"{r:.2f}" for r in x.ratio]
    return out


class Ledger:
    def __init__(self):
        self.rows = []

    def add(self, name, value, source, selector):
        if isinstance(value, (bool, np.bool_)) or not np.isfinite(value):
            raise ValueError(f"{name}: value {value!r} is not a finite number")
        if not (ROOT / source).is_file():
            raise ValueError(f"{name}: source {source} does not exist")
        v = str(int(value)) if isinstance(value, (int, np.integer)) else repr(float(value))
        self.rows.append(dict(name=name, value=v, source=source, selector=selector))


def scope_numbers(L, pre, tasks, what, d, sel):
    """The ledger rows of one scope; d = figure-data folder of the rule, sel = selections of the rule."""
    def read(f):
        x = pd.read_csv(d / f, float_precision="round_trip")      # the numbers of the ledger are the written floats exactly
        return x[x.task.isin(tasks)] if "task" in x else x

    pens = [ts.PEN_LABEL[a] for a in ts.PENALTIES]
    # tuned gains over conditioned scVI
    f = d / "tuned_gain_seed_noise.csv"; g = read(f.name); s = rel(f)
    how = f"{what}; gain = S(tuned penalty) - S(conditioned scVI), tuned = strength > 0 with the highest seed-mean S; se = sqrt(sd_a^2/n_a + sd_b^2/n_b)"
    for name, v in [("n_comparisons", len(g)), ("n_positive", (g.gain > 0).sum()), ("median", g.gain.median()), ("min", g.gain.min()),
                    ("max", g.gain.max()), ("median_se", g.se.median()), ("n_above_2se", (g.z > 2).sum()), ("n_below_minus_2se", (g.z < -2).sum())]:
        L.add(f"{pre}tuned_gain.{name}", v, s, how + f"; {name} over the penalty-task rows")
    for t in tasks:
        L.add(f"{pre}tuned_gain.task_median.{t}", g[g.task == t].gain.median(), s, f"{what}; median gain over the six penalties on {t}")
        for a in ts.PENALTIES:
            L.add(f"{pre}tuned_lam.{t}.{a}", g[(g.task == t) & (g.penalty == a)].tuned_lam.iloc[0], s, f"{what}; tuned strength of {a} on {t}")
    # pairs of penalties at tuned strengths
    f = d / "tuned_pairwise_penalty_gaps.csv"; p = read(f.name); s = rel(f)
    beyond = p[p.z.abs() > 2]
    small = beyond[beyond.task == "atac_small"]
    js = small[((small.a == "discriminator") & (small["diff"] > 0)) | ((small.b == "discriminator") & (small["diff"] < 0))]
    rest = beyond[beyond.task != "atac_small"]
    if js.empty:
        raise ValueError(f"{pre}pairs: no beyond-2-SE pair on atac_small has the JS discriminator above")
    how = f"{what}; 15 pairs of penalties per task at tuned strengths, diff = S_a - S_b, se = sqrt(sd_a^2/n_a + sd_b^2/n_b), beyond = |z| > 2"
    for name, v in [("n_comparisons", len(p)), ("n_within_2se", (p.z.abs() <= 2).sum()), ("n_beyond_2se", len(beyond)),
                    ("median_se", p.se.median()), ("n_beyond_atac_small", len(small)), ("n_beyond_atac_small_js_above", len(js)),
                    ("atac_small_js_above_min_diff", js["diff"].abs().min()), ("atac_small_js_above_max_diff", js["diff"].abs().max()),
                    ("n_beyond_outside_atac_small", len(rest)), ("n_beyond_outside_atac_small_below_0.01", (rest["diff"].abs() < 0.01).sum()),
                    ("n_beyond_outside_atac_small_above_0.02", (rest["diff"].abs() > 0.02).sum())]:
        L.add(f"{pre}pairs.{name}", v, s, how + f"; {name}")
    # conditioning: tuned penalties on both decoders, from the seed-mean selection scores
    sl = sel[sel.task.isin(tasks)]
    S = lambda key, cond: sl[(sl.key == key) & (sl.cond == cond)].set_index("task").S
    s = rel(FD / "metric_scores.csv")
    how = f"{what}; seed-mean selection score S of conditioned/unconditioned scVI and of each penalty tuned separately on each decoder"
    cond1, uncond = S("none", 1), S("none", 0)
    c1 = pd.concat([S(a, 1) - cond1 for a in ts.PENALTIES]); u = pd.concat([S(a, 0) - cond1 for a in ts.PENALTIES])
    cu = pd.concat([S(a, 1) - S(a, 0) for a in ts.PENALTIES])
    for name, v in [("n_tasks_uncond_scvi_above", (uncond - cond1 > 0).sum()), ("n_uncond_penalty_above_cond_scvi", (u > 0).sum()),
                    ("median_uncond_penalty_minus_cond_scvi", u.median()), ("n_cond_above_uncond_same_penalty", (cu > 0).sum()),
                    ("median_cond_minus_uncond_same_penalty", cu.median())]:
        L.add(f"{pre}conditioning.{name}", v, s, how + f"; {name}")
    # Figure 4: change in batch and biology score at tuned strengths
    f = d / "fig4_points.csv"; f4 = read(f.name); s = rel(f)
    pen = f4[f4.method.isin(pens)]
    how = f"{what}; tuned penalties on the conditioned decoder, dB and dC = batch and biology score minus conditioned scVI's"
    for name, v in [("n_batch_up", (pen.dB > 0).sum()), ("median_batch_change", pen.dB.median()), ("median_biology_change", pen.dC.median()),
                    ("n_biology_within_0.02", (pen.dC.abs() <= 0.02).sum()), ("n_biology_loss_above_0.05", (pen.dC < -0.05).sum())]:
        L.add(f"{pre}fig4.{name}", v, s, how + f"; {name} over the penalty-task rows")
    for t in tasks:
        L.add(f"{pre}fig4.task_median_batch.{t}", pen[pen.task == t].dB.median(), s, f"{what}; median dB over the six penalties on {t}")
        L.add(f"{pre}fig4.task_median_biology.{t}", pen[pen.task == t].dC.median(), s, f"{what}; median dC over the six penalties on {t}")
    for k, label in ts.PLACEMENT_TOOLS.items():
        x = f4[f4.method == label]
        L.add(f"{pre}fig4.tool_median_batch.{k}", x.dB.median(), s, f"{what}; median over tasks of the tool's dB ({label})")
        L.add(f"{pre}fig4.tool_median_biology.{k}", x.dC.median(), s, f"{what}; median over tasks of the tool's dC ({label})")
    # Figure 6: tasks on which each tool is above conditioned scVI
    f = d / "fig_scores_points.csv"; sp = read(f.name); s = rel(f)
    for k, (label, _, _) in ts.TOOLS.items():
        x = sp[(sp.decoder == ts.COND_LABEL[1]) & (sp.method == label)]
        L.add(f"{pre}scores.n_tasks_above_cond_scvi.{k}", (x.d > 0).sum(), s, f"{what}; tasks with S(tool, {label}) - S(conditioned scVI) > 0")
    # Figure 5: strong settings, and the same leaving one seed out
    f = d / "fig5_strong_points.csv"; sp = read(f.name); s = rel(f)
    for a in ts.PENALTIES:
        L.add(f"{pre}strong.median_max_batch_gain.{a}", sp[(sp.panel == "a") & (sp.arm == a)].value.median(), s,
              f"{what}; median over tasks of (highest batch score on the {a} curve incl. strength 0) - conditioned scVI's batch score")
    f = d / "fig5_reach_check.csv"; rc = read(f.name); s2 = rel(f)
    for a in ts.STRONG:
        L.add(f"{pre}strong.median_cost.{a}", sp[(sp.panel == "b") & (sp.arm == a)].value.median(), s,
              f"{what}; median over tasks of the biology kept by {a} at the shared batch level minus conditioned scVI's")
        L.add(f"{pre}strong.n_least_loss.{a}", rc[rc.arm == a].least_loss.sum(), s2, f"{what}; tasks on which {a} has the highest cost of the three")
    L.add(f"{pre}strong.n_weak_reaching_level", rc[rc.arm.isin(WEAK)].reaches.sum(), s2,
          f"{what}; (task, penalty) pairs among mmd, sinkhorn and barycenter whose highest batch score reaches the shared level")
    f = d / "strong_seed_omitted.csv"; so = read(f.name); s = rel(f)
    L.add(f"{pre}loso.n_combinations", (so.omitted_seed == so.omitted_seed.min()).sum(), s, f"{what}; tasks x 3 strong penalties")
    for seed in sorted(so.omitted_seed.unique()):
        x = so[so.omitted_seed == seed]
        L.add(f"{pre}loso.s{seed}.n_changed", (x.lam_seed_omitted != x.lam_all_seeds).sum(), s,
              f"{what}; combinations whose chosen strength differs from the all-seeds choice with seed {seed} omitted")
        for a in ts.STRONG:
            L.add(f"{pre}loso.s{seed}.median_cost.{a}", x[x.arm == a].value.median(), s, f"{what}; median over tasks of the cost of {a} with seed {seed} omitted")
    # Supplementary Table S9: min-max scaled selection score
    f = d / "rescaled_score_check.csv"; r = read(f.name); s = rel(f)
    pr = r[r.method.isin(ts.PENALTIES)]
    L.add(f"{pre}rescaled.n_penalty_above_unscaled", (pr.S_gap > 0).sum(), s, f"{what}; penalty-task comparisons with S_gap > 0")
    L.add(f"{pre}rescaled.n_penalty_above_scaled", (pr.S_scaled_gap > 0).sum(), s, f"{what}; penalty-task comparisons with S_scaled_gap > 0")
    for k in rescaled_score_check.KEYS[1:]:
        x = r[r.method == rescaled_score_check.LABEL[k]]
        L.add(f"{pre}rescaled.n_tasks_above_unscaled.{k}", (x.S_gap > 0).sum(), s, f"{what}; tasks with S_gap > 0 for {k}")
        L.add(f"{pre}rescaled.n_tasks_above_scaled.{k}", (x.S_scaled_gap > 0).sum(), s, f"{what}; tasks with S_scaled_gap > 0 for {k}")


def fit_numbers(L, ms, deg):
    s = rel(FD / "metric_scores.csv")
    if set(ms.tag) & set(deg.tag):
        raise ValueError("a degenerate embedding is among the fits used")
    if not deg.tag.str.startswith("A1_").all():
        raise ValueError("a degenerate embedding is not an experiment A1 fit")
    total, sweep = len(ms) + len(deg), (ms.experiment == "A1").sum() + len(deg)
    L.add("fits.scored_total", total, s, "metric_scores.csv rows + degenerate_embeddings.csv rows")
    L.add("fits.sweep_total", sweep, s, "experiment A1 rows of metric_scores.csv + the degenerate embeddings (all A1)")
    L.add("fits.baseline_total", total - sweep, s, "scored fits that are not experiment A1")
    L.add("fits.excluded_degenerate", len(deg), rel(FD / "degenerate_embeddings.csv"), "rows of degenerate_embeddings.csv")
    L.add("fits.used_total", len(ms), s, "rows of metric_scores.csv")
    L.add("fits.used.sinkhorn.cond1.sim2", ((ms.arm == "sinkhorn") & (ms.cond == 1) & (ms.task == "sim2")).sum(), s,
          "metric_scores.csv rows: arm sinkhorn, cond 1, task sim2")


def note_and_time_numbers(L, cov, tt):
    s = rel(FD / "reference_batch_coverage.csv")
    for t in ts.TASKS:
        r = cov[cov.task == t].iloc[0]
        L.add(f"note1.n_cell_types.{t}", r.n_types, s, f"distinct cell types of {t}")
        L.add(f"note1.reference_cell_types.{t}", r.ref_types, s, f"distinct cell types in the reference batch of {t}")
    L.add("note1.n_tasks_reference_has_every_type", cov.missing_types.isna().sum(), s, "tasks whose reference batch has every cell type of the task")
    s = rel(FD / "training_time.csv")
    for m in TIME_METHODS + ["none"]:
        x = tt[tt.method == m].set_index("task")
        for t in ts.TASKS:
            L.add(f"time.median_seconds.{m}.{t}", x.at[t, "median_seconds"], s, f"median fit_seconds of {m} on {t} (fit_times.csv; see training_time.csv selector)")
            if m != "none":
                L.add(f"time.ratio.{m}.{t}", x.at[t, "ratio"], s, f"median fit time of {m} / that of conditioned scVI on {t}")
        if m != "none":
            L.add(f"time.median_ratio.{m}", x.ratio.median(), s, f"median over the eight tasks of the ratio of {m}")


def main():
    fits = {r: ts.load_fits(FD, r) for r in ts.RULES}
    sel = {"available": write_tables("available", FD, fits["available"]), "no_isolated": write_tables("no_isolated", FDB, fits["no_isolated"])}
    ms = pd.read_csv(FD / "metric_scores.csv")
    deg = pd.read_csv(FD / "degenerate_embeddings.csv")
    tt = training_times(pd.read_csv(FD / "fit_times.csv"), ms.tag)
    tt.to_csv(FD / "training_time.csv", index=False)
    time_table(tt).to_csv(FD / "training_time_table.csv", index=False)
    L = Ledger()
    for pre, tasks, what in SCOPES:
        rule = "no_isolated" if pre == "isolated_omitted." else "available"
        scope_numbers(L, pre, tasks, what, FDB if rule == "no_isolated" else FD, sel[rule])
    fit_numbers(L, ms, deg)
    cov = pd.read_csv(FD / "reference_batch_coverage.csv", keep_default_na=False)
    cov["missing_types"] = cov.missing_types.replace("", np.nan)
    note_and_time_numbers(L, cov, tt)
    out = pd.DataFrame(L.rows)
    required = [n for n in REQUIRED.read_text().split() if n]
    if out.name.duplicated().any() or set(required) - set(out.name):
        raise ValueError(f"missing names: {sorted(set(required) - set(out.name))[:10]}; duplicated: {out.name[out.name.duplicated()].tolist()[:10]}")
    out.to_csv(LEDGER, index=False)
    print(f"{len(out)} rows -> {rel(LEDGER)} ({len(required)} required names)")


if __name__ == "__main__":  # pragma: no cover  # command-line entry; the functions are tested
    main()
