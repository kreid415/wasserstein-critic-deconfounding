"""Seed noise of tuned penalty readings (conditioned decoder, all eight tasks).

Reads paper/figure_data/metric_scores.csv (one row per fit used and seed). For each task and penalty the tuned strength is the
strength > 0 with the highest mean selection score (0.4 batch + 0.6 biology, unscaled); the selection is todo_selection.selections.
Writes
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

from todo_selection import PENALTIES, TASKS, load_fits, seed_means, selections


def main(fd, out, rule="available"):
    sel = selections(seed_means(load_fits(fd, rule)), keys=["none"] + PENALTIES, conds=(1,))
    gain, pair = [], []
    for t in TASKS:
        st = sel[sel.task == t]
        b = st[st.key == "none"].iloc[0]
        best = {a: st[st.key == a].iloc[0] for a in PENALTIES}
        for a in PENALTIES:
            r = best[a]
            se = np.sqrt(r.S_sd ** 2 / r.n + b.S_sd ** 2 / b.n)
            gain.append(dict(task=t, penalty=a, tuned_lam=r.lam, S=r.S, S_sd=r.S_sd, n=int(r.n),
                             gain=r.S - b.S, se=se, z=(r.S - b.S) / se))
        for a, c in itertools.combinations(PENALTIES, 2):
            ra, rc = best[a], best[c]
            se = np.sqrt(ra.S_sd ** 2 / ra.n + rc.S_sd ** 2 / rc.n)
            d = ra.S - rc.S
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
