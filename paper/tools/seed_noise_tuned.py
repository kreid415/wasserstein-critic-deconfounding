"""Seed noise of tuned penalty readings (conditioned decoder, six real scIB tasks).

Reads paper/figure_data/metric_scores.csv (one row per fit and seed). For each task and penalty
the tuned strength is the strength > 0 with the highest mean selection score
(0.4 batch + 0.6 biology, unscaled). Writes
  tuned_gain_seed_noise.csv       gain of each tuned penalty over conditioned scVI, with SE
  tuned_pairwise_penalty_gaps.csv tuned penalty minus tuned penalty, with SE
SE of a difference = sqrt(sd_a^2/n_a + sd_b^2/n_b) over seeds.
Usage: python seed_noise_tuned.py [figure_data_dir] [out_dir] [available|no_isolated]
The biology score is the mean of the metrics that exist (rule available, default) or the same without the two isolated-label metrics (no_isolated).
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

BATCH = ["ASW_label/batch", "PCR_batch", "graph_conn", "kBET", "iLISI"]
BIO = ["NMI_cluster/label", "ARI_cluster/label", "ASW_label", "cell_cycle_conservation", "isolated_label_F1",
       "isolated_label_silhouette", "cLISI", "trajectory"]
ISOLATED = ["isolated_label_F1", "isolated_label_silhouette"]
RULES = ("available", "no_isolated")  # biology = mean of the metrics that exist (NaN skipped) | the same without ISOLATED
TASKS = ["pancreas", "lung", "immune", "atac_small", "atac_large", "immune_hum_mou"]
PENALTIES = ["discriminator", "reference", "pooled", "barycenter", "mmd", "sinkhorn"]


def main(fd, out, rule="available"):
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, not {rule!r}")
    bio = [b for b in BIO if rule == "available" or b not in ISOLATED]
    m = pd.read_csv(os.path.join(fd, "metric_scores.csv"))
    m = m[(m.experiment == "A1") & (m.cond == 1) & m.task.isin(TASKS)].copy()
    m["S"] = 0.4 * m[BATCH].mean(axis=1) + 0.6 * m[bio].mean(axis=1)
    s = m.groupby(["task", "arm", "lam"]).S.agg(["mean", "std", "count"]).reset_index()
    gain, pair = [], []
    for t in TASKS:
        st = s[s.task == t]
        b = st[st.arm == "none"].iloc[0]
        best = {}
        for a in PENALTIES:
            x = st[(st.arm == a) & (st.lam > 0)]
            if x.empty:
                raise ValueError(f"no fits for {t} {a}")
            best[a] = x.loc[x["mean"].idxmax()]
            r = best[a]
            se = np.sqrt(r["std"] ** 2 / r["count"] + b["std"] ** 2 / b["count"])
            gain.append(dict(task=t, penalty=a, tuned_lam=r.lam, S=r["mean"], S_sd=r["std"], n=int(r["count"]),
                             gain=r["mean"] - b["mean"], se=se, z=(r["mean"] - b["mean"]) / se))
        for a, c in itertools.combinations(PENALTIES, 2):
            ra, rc = best[a], best[c]
            se = np.sqrt(ra["std"] ** 2 / ra["count"] + rc["std"] ** 2 / rc["count"])
            d = ra["mean"] - rc["mean"]
            pair.append(dict(task=t, a=a, b=c, diff=d, se=se, z=d / se))
    os.makedirs(out, exist_ok=True)
    g, p = pd.DataFrame(gain), pd.DataFrame(pair)
    if g.isna().any().any() or p.isna().any().any():
        raise ValueError("missing values in seed-noise tables")
    g.to_csv(os.path.join(out, "tuned_gain_seed_noise.csv"), index=False)
    p.to_csv(os.path.join(out, "tuned_pairwise_penalty_gaps.csv"), index=False)
    print(f"gains above 0: {(g.gain > 0).sum()}/{len(g)}; beyond +2 SE: {(g.z > 2).sum()}; below -2 SE: {(g.z < -2).sum()}")
    print(f"pairwise gaps within 2 SE: {(p.z.abs() <= 2).sum()}/{len(p)}")


if __name__ == "__main__":  # pragma: no cover  # command-line entry; main() is tested
    main(sys.argv[1] if len(sys.argv) > 1 else "paper/figure_data", sys.argv[2] if len(sys.argv) > 2 else "paper/figure_data",
         sys.argv[3] if len(sys.argv) > 3 else "available")
