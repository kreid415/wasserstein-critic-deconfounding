import os
import sys

import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
FD = os.path.join(HERE, "..", "figure_data")
sys.path.insert(0, HERE)
import rescaled_score_check as rsc  # noqa: E402


SIX = ["pancreas", "lung", "immune", "atac_small", "atac_large", "immune_hum_mou"]


def above(r):
    """(penalty-task comparisons above conditioned scVI unscaled, min-max scaled)."""
    pen = r[r.method.isin(rsc.PENALTIES)]
    return (pen.S_gap > 0).sum(), (pen.S_scaled_gap > 0).sum()


def test_unscaled_matches_figure3_and_counts(tmp_path):
    rsc.main(FD, str(tmp_path))
    r = pd.read_csv(tmp_path / "rescaled_score_check.csv")
    assert len(r) == 120    # 15 methods on eight tasks
    assert above(r) == (47, 33) and above(r[r.task.isin(SIX)]) == (35, 21)  # eight tasks; the six non-simulated tasks (the paper)
    s = r.S_scaled
    assert s.between(0, 1).all()


def _drop_sysvi(m):
    return m[~((m.task == "lung") & (m.arm == "sysvi"))]


def _constant_kbet(m):
    m = m.copy()
    m.loc[m.task == "lung", "kBET"] = 0.5
    return m


@pytest.mark.parametrize("edit, msg", [(_drop_sysvi, "lung: no fits for sysVI"),
                                       (_constant_kbet, "lung: a batch metric is constant")])
def test_fails_loudly_on_bad_input(tmp_path, edit, msg):
    m = edit(pd.read_csv(os.path.join(FD, "metric_scores.csv")))
    d = tmp_path / "fd"
    d.mkdir()
    m.to_csv(d / "metric_scores.csv", index=False)
    with pytest.raises(ValueError, match=msg):
        rsc.main(str(d), str(tmp_path / "out"))


def test_rule_b_counts_and_unknown_rule(tmp_path):  # test-reason: rule (b) of the refit mock-ups; catches a rule that keeps the isolated-label metrics or an unknown rule name
    rsc.main(FD, str(tmp_path), "no_isolated")
    r = pd.read_csv(tmp_path / "rescaled_score_check.csv")
    assert above(r) == (47, 33) and above(r[r.task.isin(SIX)]) == (36, 22)   # refit (b)
    with pytest.raises(ValueError, match="rule must be"):
        rsc.main(FD, str(tmp_path), "strict")
