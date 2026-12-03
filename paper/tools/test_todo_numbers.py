"""Tests of todo_numbers.py, the numbers ledger of the to-do pass (run from the repository root: python -m pytest paper/tools/test_todo_numbers.py)."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(HERE))
import todo_numbers as tn  # noqa: E402

INPUTS = ["metric_scores.csv", "degenerate_embeddings.csv", "fit_times.csv", "reference_batch_coverage.csv", "curves.csv"]
OUTPUTS = ["tuned_gain_seed_noise.csv", "tuned_pairwise_penalty_gaps.csv", "rescaled_score_check.csv", "rescaled_score_check_summary.csv",
           "fig5_reach_check.csv", "fig_scores_points.csv", "fig4_points.csv", "fig5_strong_points.csv", "strong_seed_omitted.csv"]
# the numbers the paper states for the six non-simulated tasks (Results, Supplementary Notes 5 and 6): the `six.` rows must reproduce them
PAPER_SIX = {"tuned_gain.n_comparisons": 36, "tuned_gain.n_positive": 35, "tuned_gain.n_above_2se": 24, "tuned_gain.n_below_minus_2se": 0,
             "pairs.n_comparisons": 90, "pairs.n_within_2se": 76, "pairs.n_beyond_2se": 14, "pairs.n_beyond_atac_small": 6,
             "pairs.n_beyond_atac_small_js_above": 5, "pairs.n_beyond_outside_atac_small": 8, "pairs.n_beyond_outside_atac_small_below_0.01": 8,
             "pairs.n_beyond_outside_atac_small_above_0.02": 0, "fig4.n_batch_up": 36, "fig4.n_biology_within_0.02": 22,
             "fig4.n_biology_loss_above_0.05": 3, "rescaled.n_penalty_above_unscaled": 35, "rescaled.n_penalty_above_scaled": 21,
             "conditioning.n_tasks_uncond_scvi_above": 1, "conditioning.n_uncond_penalty_above_cond_scvi": 6, "loso.n_combinations": 18}


@pytest.fixture(scope="module")
def rerun(tmp_path_factory, request):
    """todo_numbers.main on a copy of the inputs in a temporary tree (the module's paths are patched)."""
    root = tmp_path_factory.mktemp("repo")
    for d in ("figure_data", "figure_data_ruleb"):
        (root / "paper" / d).mkdir(parents=True)
    for f in INPUTS:
        shutil.copyfile(PAPER / "figure_data" / f, root / "paper/figure_data" / f)
    shutil.copyfile(PAPER / "figure_data_ruleb/curves.csv", root / "paper/figure_data_ruleb/curves.csv")
    mp = pytest.MonkeyPatch()
    mp.setattr(tn, "ROOT", root)
    mp.setattr(tn, "FD", root / "paper/figure_data")
    mp.setattr(tn, "FDB", root / "paper/figure_data_ruleb")
    mp.setattr(tn, "LEDGER", root / "paper/todo_numbers.csv")
    tn.main()
    request.addfinalizer(mp.undo)
    return root


def test_rerun_reproduces_every_committed_table_and_the_ledger(rerun):  # test-reason: golden test of the whole command: every table and the ledger are rebuilt byte for byte (a stale committed file or a nondeterministic step fails here), the ledger has the 694 required names with existing sources, and the six-task rows are the numbers the paper states
    for d in ("figure_data", "figure_data_ruleb"):
        for f in OUTPUTS + (["training_time.csv", "training_time_table.csv"] if d == "figure_data" else []):
            assert (rerun / "paper" / d / f).read_bytes() == (PAPER / d / f).read_bytes(), (d, f)
    new, old = pd.read_csv(rerun / "paper/todo_numbers.csv", dtype=str), pd.read_csv(PAPER / "todo_numbers.csv", dtype=str)
    assert new.equals(old) and list(new.columns)[:4] == ["name", "value", "source", "selector"]
    required = (HERE / "todo_required_names.txt").read_text().split()
    assert len(required) == 694 and set(required) <= set(new.name) and not new.name.duplicated().any()
    assert all((PAPER.parent / s).is_file() for s in new.source) and new.selector.notna().all()
    v = new.set_index("name").value
    assert all(float(v["six." + k]) == n for k, n in PAPER_SIX.items())
    assert float(v["six.tuned_gain.median"]) == pytest.approx(0.0174452396375344) and float(v["six.pairs.median_se"]) == pytest.approx(0.0050088456607893)
    assert float(v["fits.scored_total"]) == 3481 and float(v["fits.baseline_total"]) == 448 and float(v["fits.excluded_degenerate"]) == 5
    assert float(v["loso.n_combinations"]) == 24 and v["tuned_lam.atac_small.discriminator"] == "100.0"
    ratios = pd.read_csv(rerun / "paper/figure_data/training_time.csv")
    assert float(v["time.median_ratio.pooled"]) == pytest.approx(ratios[ratios.method == "pooled"].ratio.median(), rel=1e-12)


def test_the_run_stops_on_inconsistent_inputs(rerun, tmp_path, monkeypatch):  # test-reason: fail-loud rules of the ledger no other test runs: a degenerate embedding among the fits used or not from experiment A1, a table without the JS-discriminator pairs the paper counts, and a required name the run does not produce
    ms = pd.read_csv(rerun / "paper/figure_data/metric_scores.csv")
    deg = pd.read_csv(rerun / "paper/figure_data/degenerate_embeddings.csv")
    with pytest.raises(ValueError, match="among the fits used"):
        tn.fit_numbers(tn.Ledger(), ms, deg.assign(tag=ms.tag.iloc[:5].to_numpy()))
    with pytest.raises(ValueError, match="not an experiment A1 fit"):
        tn.fit_numbers(tn.Ledger(), ms, deg.assign(tag="CR_sim2_sinkhorn"))
    copy = rerun / "paper/fd_copy"
    shutil.copytree(rerun / "paper/figure_data", copy)
    gaps = pd.read_csv(copy / "tuned_pairwise_penalty_gaps.csv")
    gaps.assign(z=gaps.z.where(gaps.task != "atac_small", 0.0)).to_csv(copy / "tuned_pairwise_penalty_gaps.csv", index=False)
    with pytest.raises(ValueError, match="no beyond-2-SE pair"):
        tn.scope_numbers(tn.Ledger(), "", tn.ts.TASKS, "x", copy, tn.ts.selections(tn.ts.seed_means(tn.ts.load_fits(tn.FD))))
    (tmp_path / "names.txt").write_text("not.a.name\n")
    monkeypatch.setattr(tn, "REQUIRED", tmp_path / "names.txt")
    with pytest.raises(ValueError, match="missing names"):
        tn.main()


def fit_times():
    rows = []
    for t in tn.ts.TASKS:
        for arm, cond, secs in [("none", 1, [100, 300]), ("none", 0, [5000]), ("discriminator", 1, [400, 600, 800]), ("discriminator", 0, [9999]),
                                ("scvi_adv", 1, [300]), ("sysvi", 1, [200, 400]), ("scanvi", 1, [100]), ("scanvi", 0, [500])] + [
                (a, 1, [200]) for a in tn.ts.PENALTIES[1:]]:
            rows += [dict(tag=f"{t}_{arm}_{cond}_{i}", task=t, arm=arm, cond=cond, fit_seconds=s) for i, s in enumerate(secs)]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("edit, msg", [
    (lambda ft: ft, None),
    (lambda ft: ft.assign(tag="same"), "exactly the fits used"),
    (lambda ft: ft.assign(fit_seconds=ft.fit_seconds.where(ft.index != 3)), "no positive fit time"),
    (lambda ft: ft[~((ft.task == "lung") & (ft.arm == "sysvi"))], "lung: no fit times for sysvi")])
def test_training_times_on_known_fit_times_and_bad_tables(edit, msg):  # test-reason: known-answer check of the medians and ratios (penalties and conditioned scVI on the conditioned decoder only, the other methods on every fit) and of the fail-loud rules for a table that is not the fits used, a missing or non-positive fit time and a missing method
    ft = fit_times()
    if msg:
        scored = ft.tag.copy()               # the fits used; the edit changes the table, not this list, except by dropping rows (then the tags go too)
        ft = edit(ft)
        with pytest.raises(ValueError, match=msg):
            tn.training_times(ft, scored if msg == "exactly the fits used" else ft.tag)
        return
    tt = tn.training_times(ft, ft.tag).set_index(["method", "task"])
    assert len(tt) == 8 * 10
    assert tt.loc[("none", "lung")].tolist() == [2, 200, 1] and tt.loc[("discriminator", "lung")].tolist() == [3, 600, 3]    # n_fits, seconds, ratio
    assert tt.loc[("scanvi", "lung")].tolist() == [2, 300, 1.5] and tt.loc[("sysvi", "lung")].tolist() == [2, 300, 1.5]
    table = tn.time_table(tt.reset_index())
    assert table.method.iloc[0] == "conditioned scVI" and table.loc[table.method == "JS discriminator", "lung_minutes"].iloc[0] == "10.0"
    assert table.loc[table.method == "scANVI", "lung_ratio"].iloc[0] == "1.50" and list(table.columns[1:3]) == ["atac_large_minutes", "atac_large_ratio"]


def test_ledger_stops_on_a_value_that_is_not_a_number_or_a_missing_source():  # test-reason: fail-loud rule of the ledger: a NaN, a boolean or a source file that does not exist must stop the run; integers are written as integers and floats as their repr
    L = tn.Ledger()
    L.add("a", np.int64(3), "paper/todo_numbers.csv", "x")
    L.add("b", np.float64(0.1) + 0.2, "paper/todo_numbers.csv", "x")
    assert [(r["value"]) for r in L.rows] == ["3", "0.30000000000000004"]
    for bad, src in [(float("nan"), "paper/todo_numbers.csv"), (True, "paper/todo_numbers.csv"), (1, "paper/nothing.csv")]:
        with pytest.raises(ValueError):
            L.add("c", bad, src, "x")
