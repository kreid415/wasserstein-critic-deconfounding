"""Tests of the seed comparisons, strength selection and exact sign-flip tests."""
import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

import replication_tuned as rt
from replication_scores_extract import REPO, REV


@pytest.mark.parametrize("values, groups, expected", [
    ([1, 1], [0, 1], (1, 4)), ([1, 1], [0, 0], (1, 2)), ([1, -1], [0, 1], (3, 4)),
])
def test_sign_flip_p_counts_patterns_per_group(values, groups, expected):  # test-reason: independently counted ties and group flips
    assert rt.sign_flip_p(values, groups) == expected


def test_family_groups_flip_related_tasks_together_and_unknown_task_stops():  # test-reason: detects misgrouped tasks and rejects an unknown family
    tasks, taus = ["atac_small", "atac_large", "pancreas"], [1, -1, 1]
    assert rt.sign_flip_p(taus, rt.family_groups(tasks)) == (2, 4)
    assert rt.sign_flip_p(taus, tasks) == (4, 8)
    assert sorted(set(rt.family_groups(["immune", "immune_hum_mou", "sim1", "sim2"]))) == ["immune", "sim1", "sim2"]
    with pytest.raises(AssertionError, match="without a family"):
        rt.family_groups(["pancreas", "new_task"])


def test_strength_and_rank_formats():  # test-reason: integer thousands, zero and fractional ranks
    assert [rt.lam_str(x) for x in (0, 0.03, 3, 3000)] == ["0", "0.03", "3", "3{,}000"]
    assert [rt.fr(x) for x in (1, 2.5)] == ["1", "2.5"]


def test_ties_unreplicated_optimum_and_seed_checks(monkeypatch):  # test-reason: covers tied strengths and ranks, missing seeds and duplicate seeds absent from the real fits
    monkeypatch.setattr(rt, "TASKS", ["lung"])

    def scores(seeds, strengths):
        rows = []
        for cond in (0, 1):
            for arm in rt.PEN + ["none"]:
                for lam in ([0] if arm == "none" else strengths):
                    for seed in seeds:
                        # First two strengths tie, third wins. Two penalties tie for first on new seeds.
                        batch = 0.5 if not lam else 0.6 + 0.1 * (lam == 3)
                        biology = 0.4 if not lam else (0.8 if arm in rt.PEN[:2] else 0.6)
                        if seed == seeds[0]:
                            biology += 0.03
                        metrics = dict.fromkeys(rt.BATCH, batch) | dict.fromkeys(rt.BIO, np.nan)
                        metrics[rt.BIO[0]] = biology
                        rows.append(dict(task="lung", arm=arm, cond=cond, lam=lam, seed=seed, **metrics))
        return pd.DataFrame(rows)

    sweep, rep = scores(range(100, 103), [3, 2, 1]), scores(range(5), [2, 1])
    plain, cells, read, pairs, head, count = rt.compare(sweep, rep)
    assert count == 12 and not cells.tuned.any()
    assert read.lam_read.eq(1).all() and read.strengths.eq("1;2").all()
    assert read.loc[read.arm.isin(rt.PEN[:2]), "rank_rep"].eq(1.5).all()
    assert pairs.tau_b.tolist() == pytest.approx([1, 1])
    assert np.allclose(plain.C_sweep, 0.41) and np.allclose(plain.C_rep, 0.406)
    assert np.allclose(head.headroom, 0.2)
    assert np.allclose(cells.gain_rep, cells.S_rep - plain.S_rep.iloc[0])
    for s, r in [(sweep.iloc[1:], rep), (sweep, rep.iloc[1:]), (sweep, pd.concat([rep.iloc[1:], rep.iloc[[1]]]))]:
        with pytest.raises(AssertionError, match="one fit per seed"):
            rt.compare(s, r)
    with pytest.raises(AssertionError, match="unexpected seed"):
        rt.compare(sweep, rep.assign(seed=100))
    with pytest.raises(AssertionError, match="missing from sweep"):
        rt.compare(sweep[sweep.lam != 1], rep)


def test_regenerate_outputs_and_check_against_sweep(tmp_path, monkeypatch):
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", REV], capture_output=True).returncode:
        pytest.skip(f"missing run lists at {REV}")
    data, supp = rt.DATA, rt.OUT
    for name in ["metric_scores.csv", "replication_metric_scores.csv"]:
        shutil.copyfile(data / name, tmp_path / name)
    monkeypatch.setattr(rt, "DATA", tmp_path)
    monkeypatch.setattr(rt, "OUT", tmp_path)
    assert rt.main([]) == 0
    for output in tmp_path.iterdir():
        folder = supp if output.suffix == ".tex" else data
        assert output.read_bytes() == (folder / output.name).read_bytes()
    assert rt.main(["--check"]) == 0
    path = tmp_path / "replication_numbers.json"
    stats = {k: v["value"] for k, v in json.loads(path.read_text()).items()}
    assert [stats[k] for k in ("n_fits", "n_fits_planned", "n_fits_extension", "n_cells", "n_pairs",
                               "n_tuned_cells", "n_tuned_replicated", "n_gaps")] == [895, 855, 40, 163, 13, 96, 20, 195]
    read = pd.read_csv(tmp_path / "replication_readings.csv")
    cells = pd.read_csv(tmp_path / "replication_cells.csv")
    transfer = pd.read_csv(data / "transfer_strength.csv")
    grid = cells.merge(transfer, left_on=rt.METHOD, right_on=rt.PAIR + ["family"], suffixes=("", "_transfer"), validate="many_to_one")
    assert len(grid) == len(cells)
    assert grid.tuned.eq(grid.lam.eq(grid.best_lam)).all()
    tuned = grid[grid.tuned]
    assert np.allclose(tuned.S_sweep, tuned.best_S, rtol=0, atol=1e-12)
    assert stats["tuned_diff_mean"] == pytest.approx((tuned.S_rep - tuned.best_S).mean())
    s10 = (tmp_path / "tableS10.tex").read_text()
    assert s10.count(r"\multicolumn{7}") == stats["n_pairs"]
    assert s10.count(r"$^\dagger$") - 1 == read.tuned.sum()
    assert len(read) == len(rt.PEN) * stats["n_pairs"]
    path.write_text("{}")
    assert rt.main(["--check"]) == 1
