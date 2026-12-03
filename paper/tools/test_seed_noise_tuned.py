import os
import subprocess
import sys

import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
FD = os.path.join(HERE, "..", "figure_data")
sys.path.insert(0, HERE)
import seed_noise_tuned as snt  # noqa: E402


SIX = ["pancreas", "lung", "immune", "atac_small", "atac_large", "immune_hum_mou"]


def counts(g, p):
    """(comparisons, gains above 0, gains beyond +2 SE, gains beyond -2 SE, pairs, pairs within 2 SE)."""
    return len(g), (g.gain > 0).sum(), (g.z > 2).sum(), (g.z < -2).sum(), len(p), (p.z.abs() <= 2).sum()


def test_reproduces_reported_counts(tmp_path):
    snt.main(FD, str(tmp_path))
    g = pd.read_csv(tmp_path / "tuned_gain_seed_noise.csv")
    p = pd.read_csv(tmp_path / "tuned_pairwise_penalty_gaps.csv")
    assert counts(g, p) == (48, 47, 27, 0, 120, 93)  # eight tasks
    assert counts(g[g.task.isin(SIX)], p[p.task.isin(SIX)]) == (36, 35, 24, 0, 90, 76)  # the six non-simulated tasks: the numbers of the paper


@pytest.mark.parametrize("drop, msg", [
    (lambda m: (m.task == "lung") & (m.arm == "mmd"), "no fits for lung mmd"),
    (lambda m: (m.task == "lung") & (m.arm == "mmd") & (m.seed != 100), "missing values"),  # one seed: SE undefined
])
def test_fails_loudly_on_incomplete_input(tmp_path, drop, msg):
    m = pd.read_csv(os.path.join(FD, "metric_scores.csv"))
    m = m[~drop(m)]
    d = tmp_path / "fd"
    d.mkdir()
    m.to_csv(d / "metric_scores.csv", index=False)
    with pytest.raises(ValueError, match=msg):
        snt.main(str(d), str(tmp_path / "out"))


def test_rule_b_drops_the_isolated_label_metrics_and_reproduces_the_committed_rule_b_counts(tmp_path):  # test-reason: rule (b) of the refit mock-ups; catches a rule that does not drop the two isolated-label metrics or an unknown rule name
    snt.main(FD, str(tmp_path), "no_isolated")
    g = pd.read_csv(tmp_path / "tuned_gain_seed_noise.csv")
    p = pd.read_csv(tmp_path / "tuned_pairwise_penalty_gaps.csv")
    assert counts(g, p) == (48, 47, 31, 0, 120, 79)   # eight tasks, rule (b)
    assert counts(g[g.task.isin(SIX)], p[p.task.isin(SIX)]) == (36, 36, 27, 0, 90, 63)   # refit (b), six tasks
    with pytest.raises(ValueError, match="rule must be"):
        snt.main(FD, str(tmp_path), "strict")
