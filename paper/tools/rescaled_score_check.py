"""Selection score with scIB-2022-style min-max scaling, at the tuned settings of Figure 6 (conditioned decoder, all eight tasks).

Reads paper/figure_data/metric_scores.csv (one row per fit used and seed). For each task it takes the 15 methods of Figure 6 at their
settings (todo_selection.selections): conditioned scVI; the six penalties at their tuned strength (strength > 0 with the highest mean
selection score); the scvi-tools adversary; Harmony, Scanorama and sysVI at 10 dimensions at their best setting; Harmony with 50
principal components and Scanorama with 100 dimensions (defaults); PCA with 10 and 50 dimensions.
Each metric (seed mean) is min-max scaled across these 15 methods within the task, and the selection score
0.4 x batch + 0.6 x biology is recomputed. Tuned settings are not re-chosen on the scaled score.
Writes rescaled_score_check.csv (per task and method) and rescaled_score_check_summary.csv (per method).
Usage: python rescaled_score_check.py [figure_data_dir] [out_dir] [available|no_isolated]
The biology score is the mean of the metrics that exist (rule available, default) or the same without the two isolated-label metrics (no_isolated).
"""
import os
import sys

import pandas as pd

from todo_selection import BATCH, BIO, PENALTIES, TASKS, TOOLS, bio_columns, load_fits, seed_means, selection, selections  # noqa: F401  (BIO, selection: imported from here by replication_*.py)

KEYS = ["none"] + PENALTIES + [k for k in TOOLS if k != "scanvi"]  # the 15 methods
LABEL = {"none": "conditioned scVI", **{a: a for a in PENALTIES}, **{k: v[0] for k, v in TOOLS.items()}}


def main(fd, out, rule="available"):
    bio = bio_columns(rule)
    sel = selections(seed_means(load_fits(fd, rule)), keys=KEYS, conds=(1,))
    rows = []
    for t in TASKS:
        p = sel[sel.task == t].copy()
        p["method"] = p.key.map(LABEL)
        x = p[BATCH + bio].astype(float)
        rng = x.max() - x.min()
        xs = (x - x.min()) / rng.where(rng > 0)
        if xs[BATCH].isna().any().any():
            raise ValueError(f"{t}: a batch metric is constant or missing across methods")
        p["S_scaled"] = 0.4 * xs[BATCH].mean(axis=1) + 0.6 * xs[bio].mean(axis=1)
        rows.append(p)
    r = pd.concat(rows)
    for col in ("S", "S_scaled"):
        base = r[r.method == "conditioned scVI"].set_index("task")[col]
        r[col + "_gap"] = r[col] - r.task.map(base)
    r = r[["task", "method", "setting", "S", "S_scaled", "S_gap", "S_scaled_gap"]]
    summ = r[r.method != "conditioned scVI"].groupby("method", sort=False).agg(
        tasks_above_unscaled=("S_gap", lambda v: int((v > 0).sum())),
        tasks_above_scaled=("S_scaled_gap", lambda v: int((v > 0).sum())),
        median_gap_unscaled=("S_gap", "median"), median_gap_scaled=("S_scaled_gap", "median")).reset_index()
    os.makedirs(out, exist_ok=True)
    r.to_csv(os.path.join(out, "rescaled_score_check.csv"), index=False)
    summ.to_csv(os.path.join(out, "rescaled_score_check_summary.csv"), index=False)
    pen = r[r.method.isin(PENALTIES)]
    print(f"penalties above conditioned scVI: unscaled {(pen.S_gap > 0).sum()}/{len(pen)}, scaled {(pen.S_scaled_gap > 0).sum()}/{len(pen)}")


if __name__ == "__main__":  # pragma: no cover  # command-line entry; main() is tested
    main(sys.argv[1] if len(sys.argv) > 1 else "paper/figure_data", sys.argv[2] if len(sys.argv) > 2 else "paper/figure_data",
         sys.argv[3] if len(sys.argv) > 3 else "available")
