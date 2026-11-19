#!/usr/bin/env python
"""Build the count-only refit manifest and the JHPCE job tags files (user decisions 2026-11-18/19).

Rows (all copied from the sweep design of record, only counts/task/epochs/experiment changed, tags recomputed):
  RNA tasks pancreas, lung, immune, immune_hum_mou on count-only files (counts 'valid'):
    every A1 sweep row (six penalties x full strength grid x seeds 100-102 x both decoders, plus scVI 'none'),
    X1 scvi_adv rows (5 seeds), X13 scanvi (5 seeds) and sysvi (6 cycle weights x 5 seeds) rows;
    X13 CPU rows (harmony, scanorama, pca) go to a separate CPU manifest.
  ATAC peak check, atac_small_peaks and atac_large_peaks (counts 'scib'), conditioned decoder only:
    each penalty at its tuned strength on the gene-activity task (highest mean selection score in curves.csv)
    and one grid step either side, seeds 100-102; scVI 'none' seeds 100-102; scvi_adv and scanvi seeds 0-4;
    sysvi all six cycle weights, seeds 0-2.
Epochs follow scvi-tools' rule on the cell count of the file used (build_paper_manifest.scvi_epochs).
Jobs: rows are split into GPU jobs with disjoint tags, balanced by measured lane minutes per (task, arm)
(experiments/count_refit/fit_minutes.csv from the timing test); ATAC large peaks runs in its own jobs with 3 lanes.
Usage: python scripts/build_count_refit_manifest.py --sources M1.tsv M2.tsv ... --curves curves.csv
         --prepped-dir DIR --minutes fit_minutes.csv --out-dir .
"""
import argparse
import hashlib
import io
import os
import sys

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_paper_manifest as B  # noqa: E402

RNA = ["pancreas", "lung", "immune", "immune_hum_mou"]
ATAC = {"atac_small_peaks": "atac_small", "atac_large_peaks": "atac_large"}
PEN = ["discriminator", "reference", "pooled", "barycenter", "mmd", "sinkhorn"]
GPU_TOOLS = {"scvi_adv": "X1", "scanvi": "X13", "sysvi": "X13"}
CPU_TOOLS = ["harmony", "scanorama", "pca"]


def read(p):
    lines = open(p).read().splitlines()
    return pd.read_csv(io.StringIO("\n".join(l for l in lines if not l.startswith("#"))), sep="\t", dtype=str,
                       keep_default_na=False)


def tag(r):
    k = "|".join(f"{c}={r[c]}" for c in B.COLS if c not in ("tag", "experiment"))
    return (f"{r['experiment']}_{r['task']}_{r['arm']}_l{r['lam']}_c{r['cond']}_s{r['seed']}_"
            + hashlib.sha1((r["experiment"] + "|" + k).encode()).hexdigest()[:8])


def n_cells(prepped, task, counts):
    with h5py.File(os.path.join(prepped, f"{task}__{counts}.h5ad"), "r") as h:
        return int(h["obs"][h["obs"].attrs["_index"]].shape[0])


def retarget(rows, task, counts, experiment, prepped):
    r = rows.copy()
    r["task"], r["counts"], r["experiment"] = task, counts, experiment
    ep = str(B.scvi_epochs(n_cells(prepped, task, counts)))
    r.loc[r.max_epochs != "0", "max_epochs"] = ep          # rows with 0 (CPU tools) keep 0
    r["tag"] = [tag(x) for _, x in r.iterrows()]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--curves", required=True)
    ap.add_argument("--prepped-dir", required=True)
    ap.add_argument("--minutes", required=True)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--rna-jobs", type=int, default=4)
    a = ap.parse_args()
    cols = list(read(a.sources[0]).columns)
    M = pd.concat([read(p) for p in a.sources]).drop_duplicates("tag")
    out = []
    for t in RNA:
        a1 = M[(M.task == t) & (M.experiment == "A1") & M.arm.isin(PEN + ["none"])]
        tools = M[(M.task == t) & (M.experiment.isin(["X1", "X13"])) & M.arm.isin(list(GPU_TOOLS) + CPU_TOOLS)]
        tools = tools[~((tools.experiment == "X1") & (tools.arm != "scvi_adv"))]
        if a1.empty or tools.empty:
            raise ValueError(f"{t}: no sweep rows found")
        out.append(retarget(pd.concat([a1, tools]), t, "valid", "CR", a.prepped_dir))
    cv = pd.read_csv(a.curves)
    cv["S"] = 0.4 * cv.B + 0.6 * cv.C
    for t, src in ATAC.items():
        base = M[(M.task == src) & (M.cond == "1")]
        a1 = base[base.experiment == "A1"].copy()
        a1["lamf"] = a1.lam.astype(float)
        rows = []
        for arm in PEN:
            grid = sorted(a1[a1.arm == arm].lamf.unique())
            c = cv[(cv.task == src) & (cv.cond == 1) & (cv.arm == arm) & (cv.lam > 0)]
            if c.empty or not grid:
                raise ValueError(f"{src} {arm}: no curve or grid")
            best = float(c.loc[c.S.idxmax(), "lam"])
            i = int(np.argmin([abs(g - best) for g in grid]))
            keep = set(grid[max(i - 1, 0): i + 2])
            rows.append(a1[(a1.arm == arm) & a1.lamf.isin(keep)].drop(columns="lamf"))
        rows.append(a1[a1.arm == "none"].drop(columns="lamf"))
        rows.append(base[(base.arm.isin(["scvi_adv", "scanvi"])) & base.experiment.isin(["X1", "X13"])])
        sv = base[(base.arm == "sysvi") & (base.experiment == "X13")]
        rows.append(sv[sv.seed.isin(["0", "1", "2"])])
        out.append(retarget(pd.concat(rows), t, "scib", "CP", a.prepped_dir))
    allr = pd.concat(out)
    if allr.tag.duplicated().any():
        raise ValueError("duplicate tags")
    gpu = allr[~allr.arm.isin(CPU_TOOLS)][cols]
    cpu = allr[allr.arm.isin(CPU_TOOLS)][cols]
    os.makedirs(os.path.join(a.out_dir, "manifests"), exist_ok=True)
    hdr = "# count-only refit (2026-11-19): built by scripts/build_count_refit_manifest.py; see experiments/count_refit/PLAN.md\n"
    for name, d in (("count_refit.tsv", gpu), ("count_refit_cpu.tsv", cpu)):
        with open(os.path.join(a.out_dir, "manifests", name), "w") as f:
            f.write(hdr)
            d.to_csv(f, sep="\t", index=False)
    # cost and job split
    mins = pd.read_csv(a.minutes, index_col=0)
    def cost(r):
        task = r.task
        v = mins.loc[r.arm, task] if r.arm in mins.index and task in mins.columns else np.nan
        if pd.isna(v):
            raise ValueError(f"no measured minutes for {r.arm} on {task}")
        return float(v)
    gpu = gpu.copy()
    gpu["lane_min"] = [cost(r) for _, r in gpu.iterrows()]
    jobs = {}
    big = gpu[gpu.task == "atac_large_peaks"]
    rest = gpu[gpu.task != "atac_large_peaks"].copy()
    load = {f"cr{j + 1}": 0.0 for j in range(a.rna_jobs)}
    assign = {}
    # keep each (task, cond) block together where possible: assign blocks greedily by total cost
    rest["block"] = rest.task + "|" + rest.cond + "|" + rest.arm
    blocks = rest.groupby("block").lane_min.sum().sort_values(ascending=False)
    for blk, c in blocks.items():
        j = min(load, key=load.get)
        load[j] += c
        assign[blk] = j
    rest["job"] = rest.block.map(assign)
    big = big.assign(job="cpL")
    split = pd.concat([rest.drop(columns="block"), big])
    os.makedirs(os.path.join(a.out_dir, "cluster/jhpce/tags"), exist_ok=True)
    summary = []
    for j, d in split.groupby("job"):
        p = os.path.join(a.out_dir, f"cluster/jhpce/tags/count_refit_{j}.tags")
        with open(p, "w") as f:
            f.write(f"# count-only refit job {j}: {len(d)} rows of manifests/count_refit.tsv; tasks {' '.join(sorted(d.task.unique()))}\n")
            f.write("\n".join(d.tag) + "\n")
        lanes = 3 if j == "cpL" else 8
        summary.append(dict(job=j, rows=len(d), tasks=" ".join(sorted(d.task.unique())), lanes=lanes,
                            lane_hours=round(d.lane_min.sum() / 60, 1), gpu_hours=round(d.lane_min.sum() / 60 / lanes, 1)))
    s = pd.DataFrame(summary)
    os.makedirs(os.path.join(a.out_dir, "experiments/count_refit"), exist_ok=True)
    s.to_csv(os.path.join(a.out_dir, "experiments/count_refit/job_split.csv"), index=False)
    print(s.to_string(index=False))
    print("GPU rows", len(gpu), "CPU rows", len(cpu), "by task", gpu.groupby("task").size().to_dict())


if __name__ == "__main__":
    main()
