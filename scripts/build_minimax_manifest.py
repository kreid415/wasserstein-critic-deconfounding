#!/usr/bin/env python
"""Build the minimax JS discriminator arm manifest and its JHPCE job tags files.

Rows: one copy of each `discriminator` row of manifests/count_refit.tsv with arm = discriminator_minimax and the tag
recomputed by build_count_refit_manifest.tag(); every other column is unchanged (285 rows, refused otherwise).
Jobs (cluster/jhpce/tags/minimax_*.tags): mmL = the atac_large_peaks rows (3 lanes); mm1 and mm2 = all other rows
(8 lanes each), (task, cond) blocks kept whole and assigned greedily, largest first, to the lighter job. A row costs
the `discriminator` minutes of experiments/count_refit/fit_minutes.csv at its task (the new arm has not been timed).
mmT (quick test run) = task pancreas, seed 100, lowest and highest lam for each cond.
Usage: python scripts/build_minimax_manifest.py [--out-dir DIR]     (inputs are read from the repository root)
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import build_count_refit_manifest as C  # noqa: E402

ARM, SOURCE_ARM, N_ROWS = "discriminator_minimax", "discriminator", 285
LARGE = "atac_large_peaks"
LANES = {"mm1": 8, "mm2": 8, "mmL": 3}


def build_rows(manifest):
    """The minimax rows: the discriminator rows of `manifest` (DataFrame of str) with the arm and the tag replaced."""
    rows = manifest[manifest.arm == SOURCE_ARM].copy()
    if len(rows) != N_ROWS:
        raise ValueError(f"expected {N_ROWS} {SOURCE_ARM} rows in manifests/count_refit.tsv, found {len(rows)}")
    rows["arm"] = ARM
    rows["tag"] = [C.tag(r) for _, r in rows.iterrows()]
    dup = rows.tag[rows.tag.duplicated()].tolist()
    if dup:
        raise ValueError(f"duplicate minimax tags: {dup[:3]}")
    clash = sorted(set(rows.tag) & set(manifest.tag))
    if clash:
        raise ValueError(f"minimax tags collide with existing tags: {clash[:3]}")
    return rows


def split_jobs(rows, minutes):
    """({job: rows of the job}, mmT rows). Cost of a row = the discriminator minutes at its task."""
    rows = rows.copy()
    cost = minutes.loc[SOURCE_ARM]
    missing = sorted(set(rows.task) - set(cost.dropna().index))
    if missing:
        raise ValueError(f"no measured {SOURCE_ARM} minutes for tasks {missing}")
    rows["lane_min"] = [float(cost[t]) for t in rows.task]
    jobs = {"mmL": rows[rows.task == LARGE]}
    rest = rows[rows.task != LARGE].copy()
    rest["block"] = rest.task + "|" + rest.cond
    blocks = rest.groupby("block").lane_min.sum().reset_index().sort_values(["lane_min", "block"],
                                                                             ascending=[False, True])
    load, assign = {"mm1": 0.0, "mm2": 0.0}, {}
    for blk, c in zip(blocks.block, blocks.lane_min):
        j = min(load, key=lambda k: (load[k], k))
        load[j] += c
        assign[blk] = j
    for j in load:
        jobs[j] = rest[rest.block.map(assign) == j]
    # quick test run: pancreas, seed 100, lowest and highest lam of each cond
    p = rows[(rows.task == "pancreas") & (rows.seed == "100")].copy()
    p["lamf"] = p.lam.astype(float)
    test = pd.concat([p[(p.cond == c) & p.lamf.isin([p[p.cond == c].lamf.min(), p[p.cond == c].lamf.max()])]
                      for c in sorted(p.cond.unique())])
    if len(test) != 4:
        raise ValueError(f"quick test run must hold 4 rows, found {len(test)}")
    return jobs, test


def write_tags(path, comment, tags):
    with open(path, "w", newline="\n") as f:
        f.write(f"# {comment}\n")
        f.write("\n".join(tags) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    manifest = C.read(os.path.join(ROOT, "manifests", "count_refit.tsv"))
    minutes = pd.read_csv(os.path.join(ROOT, "experiments", "count_refit", "fit_minutes.csv"), index_col=0)
    rows = build_rows(manifest)[list(manifest.columns)]
    jobs, test = split_jobs(rows, minutes)
    out = lambda *p: os.path.join(a.out_dir, *p)
    for d in ("manifests", "cluster/jhpce/tags", "experiments/minimax_arm"):
        os.makedirs(out(d), exist_ok=True)
    with open(out("manifests", "count_refit_minimax.tsv"), "w", newline="\n") as f:
        f.write("# minimax JS discriminator arm (discriminator_minimax): built by scripts/build_minimax_manifest.py "
                "from the discriminator rows of manifests/count_refit.tsv\n")
        rows.to_csv(f, sep="\t", index=False, lineterminator="\n")
    summary = []
    for j in ("mm1", "mm2", "mmL"):
        d = jobs[j]
        write_tags(out("cluster/jhpce/tags", f"minimax_{j}.tags"),
                   f"minimax arm job {j}: {len(d)} rows of manifests/count_refit_minimax.tsv; "
                   f"tasks {' '.join(sorted(d.task.unique()))}", d.tag)
        lane_h = round(d.lane_min.sum() / 60, 2)
        summary.append(dict(job=j, rows=len(d), tasks=" ".join(sorted(d.task.unique())), lanes=LANES[j],
                            lane_hours=lane_h, gpu_hours=round(lane_h / LANES[j], 2)))
    write_tags(out("cluster/jhpce/tags", "minimax_test_mmT.tags"),
               f"minimax arm quick test run mmT: {len(test)} rows of manifests/count_refit_minimax.tsv "
               f"(pancreas, seed 100, lowest and highest lam of each cond)", test.tag)
    pd.DataFrame(summary).to_csv(out("experiments/minimax_arm/job_split.csv"), index=False, lineterminator="\n")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":  # pragma: no cover - CLI entry; the test runs main() in-process
    main()
