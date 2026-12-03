"""Which penalties reach the shared strong batch level of Figure 5, and who loses least biology there.

Reads paper/figure_data/curves.csv (batch-conditioned decoder, all eight tasks; rows with n_fail > 0 are seed means of the remaining
seeds and are used). For each task the shared level is the lowest of the highest batch scores (over fitted strengths) of the pooled
critic, reference critic and JS discriminator; the same rule as fig5_strong.py (todo_selection.strong_reading).
Writes figure_data/fig5_reach_check.csv: task, arm, max_B (highest batch score of the penalty), level, reaches (max_B >= level),
cost (most biology kept at batch >= level minus conditioned scVI's biology; only for the three penalties) and least_loss
(1 for the three-penalty arm with the highest cost on the task).
Usage: python fig5_reach_check.py [figure_data_dir]
"""
import sys
from pathlib import Path

import pandas as pd

from todo_selection import PENALTIES as ARMS, STRONG, TASKS, strong_reading  # noqa: F401


def compute(cv):
    cv = cv[(cv.cond == 1) & cv.task.isin(TASKS)]
    assert set(cv.task) == set(TASKS), "a task is missing from curves.csv"
    assert cv[["lam", "B", "C"]].notna().all().all(), "NaN in curves.csv"
    return strong_reading(cv)[["task", "arm", "max_B", "level", "reaches", "cost", "least_loss"]]


def main(fd):
    fd = Path(fd)
    d = compute(pd.read_csv(fd / "curves.csv"))
    d.to_csv(fd / "fig5_reach_check.csv", index=False)
    print("reaches by arm:", d.groupby("arm").reaches.sum().to_dict(), "| least loss:", d[d.least_loss == 1].arm.value_counts().to_dict())


if __name__ == "__main__":  # pragma: no cover  # command-line entry; compute() is tested
    main(sys.argv[1] if len(sys.argv) > 1 else "paper/figure_data")
