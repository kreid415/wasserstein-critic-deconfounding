"""Which penalties reach the shared strong batch level of Figure 5, and who loses least biology there.

Reads paper/figure_data/curves.csv (batch-conditioned decoder, six real tasks). For each task the shared level is the lowest of the
highest batch scores (over fitted strengths) of the pooled critic, reference critic and JS discriminator; the same rule as fig5_strong.py.
Writes figure_data/fig5_reach_check.csv: task, arm, max_B (highest batch score of the penalty), level, reaches (max_B >= level),
cost (most biology kept at batch >= level minus conditioned scVI's biology; only for the three penalties) and least_loss
(1 for the three-penalty arm with the highest cost on the task).
Usage: python fig5_reach_check.py [figure_data_dir]
"""
import sys
from pathlib import Path
import pandas as pd

TASKS = ["pancreas", "lung", "immune", "atac_small", "atac_large", "immune_hum_mou"]
ARMS = ["discriminator", "reference", "pooled", "barycenter", "mmd", "sinkhorn"]
STRONG = ["pooled", "reference", "discriminator"]


def compute(cv):
    cv = cv[(cv.cond == 1) & cv.task.isin(TASKS)]
    assert set(cv.task) == set(TASKS), "a real task is missing from curves.csv"
    assert cv.n_fail.sum() == 0 and cv[["lam", "B", "C"]].notna().all().all(), "failed fit or NaN in curves.csv"
    rows = []
    for t in TASKS:
        e = cv[cv.task == t]
        c0 = e[e.lam == 0].C.iloc[0]
        lvl = min(e[e.arm == a].B.max() for a in STRONG)
        cost = {a: e[(e.arm == a) & (e.B >= lvl)].C.max() - c0 for a in STRONG}
        best = max(cost, key=cost.get)
        for a in ARMS:
            g = e[e.arm == a]
            rows.append(dict(task=t, arm=a, max_B=g.B.max(), level=lvl, reaches=int(g.B.max() >= lvl),
                             cost=cost.get(a, float("nan")), least_loss=int(a == best)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    fd = Path(sys.argv[1] if len(sys.argv) > 1 else "paper/figure_data")
    d = compute(pd.read_csv(fd / "curves.csv"))
    d.to_csv(fd / "fig5_reach_check.csv", index=False)
    print("reaches by arm:", d.groupby("arm").reaches.sum().to_dict(), "| least loss:", d[d.least_loss == 1].arm.value_counts().to_dict())
