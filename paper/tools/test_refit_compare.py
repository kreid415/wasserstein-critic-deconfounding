import pandas as pd
import pytest

import refit_compare as rc


def _write(d, shift, order):
    """transfer_strength.csv with a penalty x task x decoder grid; best_S of penalty i on every task = order[i] (+ shift on pancreas)."""
    rows = []
    for cond in (0, 1):
        for task in rc.REAL:
            for i, f in enumerate(rc.PEN):
                s = order[i] + (shift if task == "pancreas" else 0)
                rows.append(dict(cond=cond, family=f, task=task, best_lam=10.0 * (1 + (shift > 0 and task == "pancreas")),
                                 best_B=0.6, best_C=0.6, best_S=0.6 + s, best_S_minus_plain_scvi=s))
    # a method that is not a penalty must be ignored
    rows.append(dict(cond=1, family="harmony", task="lung", best_lam=2.0, best_B=0, best_C=0, best_S=0, best_S_minus_plain_scvi=0))
    d.mkdir()
    pd.DataFrame(rows).to_csv(d / "transfer_strength.csv", index=False)
    return d


def test_compare_counts_changes_and_ranks(tmp_path):  # test-reason: known-answer test of the tuned-reading comparison used for the refit change list
    o = _write(tmp_path / "o", 0, [0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    a = _write(tmp_path / "a", 1, [0.01, 0.02, 0.03, 0.04, 0.05, 0.06])      # pancreas strength moved, every score +1
    b = _write(tmp_path / "b", 0, [0.06, 0.05, 0.04, 0.03, 0.02, 0.01])      # order reversed, no strength moved
    cmp = rc.compare(dict(orig=o, a=a, b=b))
    assert len(cmp) == 72 and cmp.lam_changed_a.sum() == 12 and cmp.lam_changed_b.sum() == 0   # 6 penalties x 2 decoders on pancreas
    s = rc.summary(cmp).set_index(["run", "scope"])
    assert s.loc[("a", "RNA"), "lam_changed"] == 12 and s.loc[("a", "all six"), "n_readings"] == 72
    assert s.loc[("orig", "RNA"), "above_plain"] == 48 and s.loc[("orig", "all six"), "above_plain"] == 72
    mr = rc.mean_ranks(cmp).set_index(["run", "cond", "family"])
    assert mr.loc[("orig", 1, "sinkhorn"), "mean_rank"] == 1 and mr.loc[("b", 1, "sinkhorn"), "mean_rank"] == 6
    assert mr.loc[("b", 0, "discriminator"), "order"] == 1
    out = rc.main(dict(orig=o, a=a, b=b), tmp_path / "out")
    assert out.equals(cmp) and (tmp_path / "out/mean_rank_best_S.csv").is_file()


def test_incomplete_table_is_rejected(tmp_path):  # test-reason: a missing penalty row must stop the comparison, not be skipped
    d = _write(tmp_path / "o", 0, [0.01] * 6)
    ts = pd.read_csv(d / "transfer_strength.csv")
    ts[ts.family != "mmd"].to_csv(d / "transfer_strength.csv", index=False)
    with pytest.raises(ValueError):
        rc.tuned(d)
