"""Readings at each penalty's tuned strength: original run, count-only refit with rule (a) and with rule (b).

Reads transfer_strength.csv of three figure-data folders (original run, refit (a), refit (b)); the tuned reading of a penalty on a
task and decoder is its best_lam row (best selection score, 0.4 batch + 0.6 biology, over the fitted strengths above 0; not the
b*-matched `lam`). RNA = the four tasks that were refitted on count-only cells; the two ATAC tasks keep their original fits in the
refit runs, so they change only through rule (b).
Writes into OUT:
  tuned_readings_compare.csv   one row per decoder, penalty and task: best_lam, best_B, best_C, best_S, best_S_minus_plain_scvi in the
                               three runs, plus lam_changed_a / lam_changed_b
  tuned_readings_summary.csv   counts per run: tuned strength changed, penalties above plain scVI (RNA readings and all six tasks)
  mean_rank_best_S.csv         descriptive mean rank of the six penalties by best_S over the six real tasks, per decoder and run
Usage: python refit_compare.py ORIG_FIGURE_DATA REFIT_A_FIGURE_DATA REFIT_B_FIGURE_DATA OUT
"""
import sys
from pathlib import Path

import pandas as pd

REAL = ["pancreas", "lung", "immune", "atac_small", "atac_large", "immune_hum_mou"]
RNA = ["pancreas", "lung", "immune", "immune_hum_mou"]
PEN = ["discriminator", "reference", "pooled", "barycenter", "mmd", "sinkhorn"]
KEYS = ["cond", "family", "task"]
COLS = ["best_lam", "best_B", "best_C", "best_S", "best_S_minus_plain_scvi"]
RUNS = ["orig", "a", "b"]


def tuned(fd):
    ts = pd.read_csv(Path(fd) / "transfer_strength.csv")
    ts = ts[ts.family.isin(PEN) & ts.task.isin(REAL)]
    if ts.duplicated(KEYS).any() or len(ts) != 2 * len(PEN) * len(REAL):
        raise ValueError(f"{fd}: expected one tuned row per decoder, penalty and real task, got {len(ts)}")
    return ts.set_index(KEYS)[COLS]


def compare(dirs):
    """dirs = {run: figure_data folder} for the three runs; one wide table."""
    wide = pd.concat({r: tuned(dirs[r]) for r in RUNS}, axis=1)
    wide.columns = [f"{c}_{r}" for r, c in wide.columns]
    for r in ("a", "b"):
        wide[f"lam_changed_{r}"] = wide.best_lam_orig != wide[f"best_lam_{r}"]
    return wide.reset_index()


def summary(cmp):
    rows = []
    for r in RUNS:
        for scope, tasks in (("RNA", RNA), ("all six", REAL)):
            d = cmp[cmp.task.isin(tasks)]
            rows.append(dict(run=r, scope=scope, n_readings=len(d),
                             lam_changed=int(d[f"lam_changed_{r}"].sum()) if r != "orig" else 0,
                             above_plain=int((d[f"best_S_minus_plain_scvi_{r}"] > 0).sum()),
                             median_gain=d[f"best_S_minus_plain_scvi_{r}"].median()))
    return pd.DataFrame(rows)


def mean_ranks(cmp):
    """Mean over the six real tasks of each penalty's rank by best_S within task and decoder (1 = highest; ties share the mean rank)."""
    out = []
    for r in RUNS:
        rk = cmp.groupby(["cond", "task"])[f"best_S_{r}"].rank(ascending=False, method="average")
        m = rk.groupby([cmp.cond, cmp.family]).mean().rename("mean_rank").reset_index()
        m["run"] = r
        m["order"] = m.groupby("cond").mean_rank.rank(method="min").astype(int)
        out.append(m)
    return pd.concat(out)[["run", "cond", "family", "mean_rank", "order"]]


def main(dirs, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cmp = compare(dirs)
    cmp.to_csv(out / "tuned_readings_compare.csv", index=False)
    summary(cmp).to_csv(out / "tuned_readings_summary.csv", index=False)
    mean_ranks(cmp).to_csv(out / "mean_rank_best_S.csv", index=False)
    return cmp


if __name__ == "__main__":  # pragma: no cover  # command-line entry; main() is tested
    main(dict(zip(RUNS, sys.argv[1:4])), sys.argv[4])
