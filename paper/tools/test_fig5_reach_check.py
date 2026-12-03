"""Tests for fig5_reach_check.py: it agrees with the values drawn in Figure 5b and its rules hold on a small made-up table."""
import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig5_reach_check as m

FD = Path(__file__).resolve().parents[1] / "figure_data"


def test_cost_matches_figure_5b_points():
    d = m.compute(pd.read_csv(FD / "curves.csv"))
    f5 = pd.read_csv(FD / "fig5_strong_points.csv")
    f5 = f5[f5.panel == "b"].set_index(["task", "arm"]).value
    for _, r in d[d.arm.isin(m.STRONG)].iterrows():
        assert r.cost == pytest.approx(f5[(r.task, r.arm)], abs=1e-12)


def test_three_strong_penalties_reach_and_exactly_one_arm_per_task_has_least_loss():
    d = m.compute(pd.read_csv(FD / "curves.csv"))
    assert (d[d.arm.isin(m.STRONG)].reaches == 1).all()
    assert (d.groupby("task").least_loss.sum() == 1).all()


def test_rule_on_made_up_curves():
    rows = []
    for t in m.TASKS:
        for a in m.ARMS:
            hi = 0.9 if a in m.STRONG else 0.6
            rows += [dict(task=t, cond=1, arm=a, lam=0.0, B=0.5, C=0.7, n_fail=0),   # n_fail > 0 (seed means of the remaining seeds) is accepted
                     dict(task=t, cond=1, arm=a, lam=1.0, B=hi, C=0.6 if a == "pooled" else 0.5, n_fail=2 if a == "mmd" else 0)]
    d = m.compute(pd.DataFrame(rows))
    assert len(d) == 8 * 6 and set(d.task) == set(m.TASKS)   # eight tasks
    assert d[d.arm.isin(["mmd", "sinkhorn", "barycenter"])].reaches.sum() == 0
    assert set(d[d.least_loss == 1].arm) == {"pooled"}
