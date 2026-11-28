#!/usr/bin/env python
"""Read the new scores of the tuned-strength replication and compare them with the committed predictions.

The rule is committed before any new score exists.  Batch score B = mean of the five batch metrics (all must be finite);
biology score C = mean of the finite biology metrics (a metric may be absent or NaN); selection score S = 0.4 B + 0.6 C.
Per (task, arm): gain_new = mean S of its fits - mean S of the task's "none" fits; shrinkage = gain_new - gain_tuning.
Usage: python readout.py --fits fits_all.tsv --scores DIR [DIR ...] --predictions predictions.csv --out OUT
                         [--boot 10000] [--seed 0] [--allow-missing FILE]
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

BATCH = ["ASW_label/batch", "PCR_batch", "graph_conn", "kBET", "iLISI"]
BIO = ["NMI_cluster/label", "ARI_cluster/label", "ASW_label", "isolated_label_F1", "isolated_label_silhouette",
       "cLISI", "cell_cycle_conservation", "trajectory"]
CELLS = ["task", "arm", "lam", "kind", "n_seeds", "S_new_mean", "S_plain_new_mean", "gain_tuning", "gain_new", "shrinkage",
         "above_scvi_new"]


def need(ok, msg):
    if not ok:
        sys.exit(f"error: {msg}")


def find(dirs, name):
    """First DIR/name that exists, else None."""
    return next((p for p in (os.path.join(d, name) for d in dirs) if os.path.exists(p)), None)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def selection_score(path, tag):
    row = pd.read_csv(path)
    need(len(row) == 1, f"tag {tag}: {path} has {len(row)} rows, expected one")
    b = np.array([row[c].iloc[0] if c in row else np.nan for c in BATCH], dtype=float)
    need(np.isfinite(b).all(), f"tag {tag}: a batch metric is absent or not finite in {path}")
    c = np.array([row[c].iloc[0] if c in row else np.nan for c in BIO], dtype=float)
    need(np.isfinite(c).any(), f"tag {tag}: no biology metric is finite in {path}")
    return 0.4 * b.mean() + 0.6 * c[np.isfinite(c)].mean()


def read_scores(fits, dirs, allowed):
    """Selection score of every fit, as a column S; fits whose score file is missing but allowed are dropped."""
    S, sha = {}, {}
    for tag in fits.tag:
        p = find(dirs, tag + ".csv")
        if p is None:
            need(tag in allowed, f"no score file for tag {tag} in {dirs}")
            continue
        S[tag], sha[p] = selection_score(p, tag), sha256(p)
    return fits.assign(S=fits.tag.map(S)).dropna(subset=["S"]), sha


def bootstrap_ci(groups, real, boot, seed):
    """95% percentile interval of the mean real-cell shrinkage: fits resampled with replacement within every
    (task, arm) group and every task's 'none' group."""
    rng = np.random.default_rng(seed)

    def means(v):
        return v[rng.integers(0, len(v), (boot, len(v)))].mean(axis=1)

    plain = {t: means(groups[(t, "none")]) for t in sorted(real.task.unique())}
    shrink = np.mean([means(groups[(r.task, r.arm)]) - plain[r.task] - r.gain_tuning for r in real.itertuples()], axis=0)
    return [float(x) for x in np.percentile(shrink, [2.5, 97.5])]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", required=True)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-missing")
    a = ap.parse_args(argv)
    fits = pd.read_csv(a.fits, sep="\t", dtype=str, keep_default_na=False)
    need(not fits.tag.duplicated().any(), f"{a.fits}: duplicate tags")
    pred = pd.read_csv(a.predictions, dtype={"lam": str}, float_precision="round_trip")
    inputs = [a.fits, a.predictions]
    allowed = set()
    if a.allow_missing:
        inputs.append(a.allow_missing)
        with open(a.allow_missing) as f:
            allowed = set(f.read().split())
    fits, sha = read_scores(fits, a.scores, allowed)
    groups = {k: g.S.to_numpy() for k, g in fits.groupby(["task", "arm"])}

    rows = []
    for r in pred.itertuples():
        need((r.task, r.arm) in groups and (r.task, "none") in groups, f"no scored fits for {r.task} {r.arm} or for its 'none' arm")
        mine, plain = groups[(r.task, r.arm)].mean(), groups[(r.task, "none")].mean()
        rows.append(dict(task=r.task, arm=r.arm, lam=r.lam, kind=r.kind, n_seeds=len(groups[(r.task, r.arm)]),
                         S_new_mean=mine, S_plain_new_mean=plain, gain_tuning=r.gain_tuning, gain_new=mine - plain,
                         shrinkage=mine - plain - r.gain_tuning, above_scvi_new=bool(mine - plain > 0), S_tuning=r.S_tuning))
    cells = pd.DataFrame(rows)
    real = cells[cells.kind == "real"]
    tau = {t: float(kendalltau(g.S_tuning, g.S_new_mean, variant="b")[0]) for t, g in cells.groupby("task")}
    summary = dict(
        primary_mean_shrinkage=float(real.shrinkage.mean()),
        ci95=bootstrap_ci(groups, real, a.boot, a.seed),
        n_real_cells=len(real),
        n_real_above_scvi_new=int(real.above_scvi_new.sum()),
        n_real_above_scvi_tuning=int((real.gain_tuning > 0).sum()),
        sim_mean_shrinkage=float(cells[cells.kind == "sim"].shrinkage.mean()),
        tau_b_by_task=tau,
        boot=a.boot,
        seed=a.seed,
        sha256={p: sha256(p) for p in inputs} | sha)
    os.makedirs(a.out, exist_ok=True)
    cells[CELLS].to_csv(os.path.join(a.out, "readout_cells.csv"), index=False, lineterminator="\n")
    with open(os.path.join(a.out, "readout_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")


if __name__ == "__main__":  # pragma: no cover  # command-line entry
    main()
