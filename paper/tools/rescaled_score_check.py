"""Selection score with scIB-2022-style min-max scaling, at the tuned settings of Figure 3a (conditioned decoder).

Reads paper/figure_data/metric_scores.csv (one row per fit and seed). For each real task it takes the 15 methods of
Figure 3a at their Figure 3 settings: conditioned scVI; the six penalties at their tuned strength (strength > 0 with the
highest mean selection score); the scvi-tools adversary; Harmony, Scanorama and sysVI at 10 dimensions at their best
setting; Harmony with 50 principal components and Scanorama with 100 dimensions (defaults); PCA with 10 and 50 dimensions.
Each metric (seed mean) is min-max scaled across these 15 methods within the task, and the selection score
0.4 x batch + 0.6 x biology is recomputed. Tuned settings are not re-chosen on the scaled score.
Writes rescaled_score_check.csv (per task and method) and rescaled_score_check_summary.csv (per method).
Usage: python rescaled_score_check.py [figure_data_dir] [out_dir] [available|no_isolated]
The biology score is the mean of the metrics that exist (rule available, default) or the same without the two isolated-label metrics (no_isolated).
"""
import os
import sys

import pandas as pd

BATCH = ["ASW_label/batch", "PCR_batch", "graph_conn", "kBET", "iLISI"]
BIO = ["NMI_cluster/label", "ARI_cluster/label", "ASW_label", "cell_cycle_conservation", "isolated_label_F1",
       "isolated_label_silhouette", "cLISI", "trajectory"]
ISOLATED = ["isolated_label_F1", "isolated_label_silhouette"]
RULES = ("available", "no_isolated")  # biology = mean of the metrics that exist (NaN skipped) | the same without ISOLATED
TASKS = ["pancreas", "lung", "immune", "atac_small", "atac_large", "immune_hum_mou"]
PENALTIES = ["discriminator", "reference", "pooled", "barycenter", "mmd", "sinkhorn"]
TOOLS_FIXED = {"scvi-tools adversary": "scvi_adv|0|10", "Harmony, 50 PCs (default)": "harmony|2|50",
               "Scanorama, 100 dims (default)": "scanorama|20|100", "PCA, 10 dims": "pca|0|10", "PCA, 50 dims": "pca|0|50"}
TOOLS_TUNED = {"Harmony, 10 dims (tuned)": "harmony", "Scanorama, 10 dims (tuned)": "scanorama", "sysVI, 10 dims (tuned)": "sysvi"}


def selection(df, bio=BIO):
    return 0.4 * df[BATCH].mean(axis=1) + 0.6 * df[bio].mean(axis=1)


def pick(g, task):
    d = g[g.task == task]
    out = {}

    def one(x, what):
        if x.empty:
            raise ValueError(f"{task}: no fits for {what}")
        return x.loc[x.S.idxmax()]
    out["conditioned scVI"] = one(d[d.arm == "none"], "conditioned scVI")
    for a in PENALTIES:
        out[a] = one(d[(d.arm == a) & (d.lam > 0)], a)
    for name, setting in TOOLS_FIXED.items():
        out[name] = one(d[d.setting == setting], name)
    for name, arm in TOOLS_TUNED.items():
        out[name] = one(d[(d.arm == arm) & (d.dims == "10")], name)
    return pd.DataFrame(out).T


def main(fd, out, rule="available"):
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, not {rule!r}")
    bio = [b for b in BIO if rule == "available" or b not in ISOLATED]
    m = pd.read_csv(os.path.join(fd, "metric_scores.csv"))
    tools = ~m.arm.isin(PENALTIES + ["none"])
    m = m[m.task.isin(TASKS) & ((m.cond == 1) | tools)].copy()
    g = m.groupby(["task", "arm", "setting"])[BATCH + bio].mean().reset_index()
    g["S"] = selection(g, bio)
    g["lam"] = g.setting.str.split("|").str[1].astype(float)
    g["dims"] = g.setting.str.split("|").str[2]
    rows = []
    for t in TASKS:
        p = pick(g, t)
        x = p[BATCH + bio].astype(float)
        rng = x.max() - x.min()
        xs = (x - x.min()) / rng.where(rng > 0)
        if xs[BATCH].isna().any().any():
            raise ValueError(f"{t}: a batch metric is constant or missing across methods")
        p["S_scaled"] = 0.4 * xs[BATCH].mean(axis=1) + 0.6 * xs[bio].mean(axis=1)
        p["task"] = t
        rows.append(p)
    r = pd.concat(rows).rename_axis("method").reset_index()
    for col in ("S", "S_scaled"):
        r[col] = r[col].astype(float)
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
