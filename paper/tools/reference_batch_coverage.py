#!/usr/bin/env python
"""Reference-batch coverage of the eight tasks (Supplementary Note 1), from one saved latent file per task.

For each task it reads the conditioned-scVI fit (arm none, cond 1, experiment A1, seed 100) listed in the sweep run's
inputs/latents.tsv + inputs/manifest.tsv, takes `batch`, `celltype` and the config's `reference_name` from the .npz, checks that the
reference is the batch with the highest cell-type entropy (ties: the larger batch) and writes
  paper/figure_data/reference_batch_coverage.csv   task, n_cells, n_batches, n_types, reference, ref_types, missing_types
  paper/figure_data/reference_batch_coverage.json  the run folder and the sha256 of the latents.tsv that was read
(ref_types = distinct cell types in the reference batch; missing_types = ';'-joined types absent from it.)
Usage: python paper/tools/reference_batch_coverage.py [--run RUN_DIR] [--out DIR]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from todo_selection import TASKS

RUN = Path("/home/kendall/experiment_data/wasserstein-critic-deconfounding/sweep_analysis_todo_a_20261202")
OUT = Path(__file__).resolve().parents[1] / "figure_data"


def reference_by_entropy(batch, celltype):
    """The batch with the highest cell-type entropy; ties go to the larger batch."""
    best = {}
    for b in np.unique(batch):
        p = np.unique(celltype[batch == b], return_counts=True)[1] / (batch == b).sum()
        best[b] = (round(float(-(p * np.log(p)).sum()), 12), int((batch == b).sum()))
    return max(best, key=best.get)


def coverage(task, npz):
    z = np.load(npz, allow_pickle=True)
    batch, celltype = z["batch"].astype(str), z["celltype"].astype(str)
    ref = json.loads(str(z["config"].item()))["reference_name"]
    if ref != reference_by_entropy(batch, celltype):
        raise ValueError(f"{task}: reference {ref} is not the batch with the highest cell-type entropy")
    in_ref = set(celltype[batch == ref])
    return dict(task=task, n_cells=len(batch), n_batches=len(set(batch)), n_types=len(set(celltype)), reference=ref,
                ref_types=len(in_ref), missing_types=";".join(sorted(set(celltype) - in_ref)))


def main(run, out):
    run = Path(run)
    lat = run / "inputs" / "latents.tsv"
    paths = dict(ln.rstrip("\n").split("\t") for ln in lat.read_text().splitlines() if ln.strip())
    lines = [ln for ln in (run / "inputs" / "manifest.tsv").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    man = pd.DataFrame([ln.split("\t") for ln in lines[1:]], columns=lines[0].split("\t"))
    rows = []
    for t in TASKS:
        tags = man[(man.task == t) & (man.arm == "none") & (man.cond == "1") & (man.seed == "100") & (man.experiment == "A1")].tag
        if len(tags) != 1 or tags.iloc[0] not in paths:
            raise ValueError(f"{t}: expected one conditioned-scVI seed-100 latent in {lat}, found {list(tags)}")
        rows.append(coverage(t, paths[tags.iloc[0]]))
    Path(out).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(Path(out) / "reference_batch_coverage.csv", index=False)
    (Path(out) / "reference_batch_coverage.json").write_text(
        json.dumps(dict(run_folder=str(run), latents_tsv_sha256=hashlib.sha256(lat.read_bytes()).hexdigest()), indent=2) + "\n")
    return pd.DataFrame(rows)


if __name__ == "__main__":  # pragma: no cover  # command-line entry; main() is tested
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(RUN))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    print(main(a.run, a.out).to_string(index=False))
