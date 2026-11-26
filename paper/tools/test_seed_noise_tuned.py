import os
import subprocess
import sys

import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
FD = os.path.join(HERE, "..", "figure_data")
sys.path.insert(0, HERE)
import seed_noise_tuned as snt  # noqa: E402


def test_reproduces_reported_counts(tmp_path):
    snt.main(FD, str(tmp_path))
    g = pd.read_csv(tmp_path / "tuned_gain_seed_noise.csv")
    p = pd.read_csv(tmp_path / "tuned_pairwise_penalty_gaps.csv")
    assert len(g) == 36 and len(p) == 90
    assert (g.gain > 0).sum() == 35 and (g.z > 2).sum() == 24 and (g.z < -2).sum() == 0  # refit (a); original run 33, 20, 0
    assert (p.z.abs() <= 2).sum() == 76  # refit (a); original run 75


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
    assert (g.gain > 0).sum() == 36 and (g.z > 2).sum() == 27 and (p.z.abs() <= 2).sum() == 63   # refit (b)
    with pytest.raises(ValueError, match="rule must be"):
        snt.main(FD, str(tmp_path), "strict")
