"""Placement components (Pass 36): how often the penalties, with the batch-conditioned decoder, score above plain scVI on the batch
score and on the biology score separately, at each penalty's strength chosen on the other task families. Counts the 36
combinations of real task and penalty (six tasks x six penalties); "above" means strictly greater. Reads
paper/figure_data/transfer_strength.csv (rows with cond == 1: B = batch score, C = biology score, seed means at the transferred
strength lam) and paper/figure_data/curves.csv (plain scVI = rows with lam == 0 and cond == 1: B, C). Both are copies of the
sweep-analysis tables (SHA-256 in paper/figure_data/MANIFEST.sha256). Stops if 0.4 x (B difference) + 0.6 x (C difference) differs
from the column S_minus_plain_scvi by 1e-12 or more. Writes paper/figure_data/placement_components.json.
Run from the repository root:  python paper/tools/placement_components.py"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper/figure_data"
REAL = ["pancreas", "lung", "immune", "immune_hum_mou", "atac_small", "atac_large"]
PENALTIES = ["discriminator", "reference", "pooled", "barycenter", "mmd", "sinkhorn"]


def numbers(ts, cv):
    ts = ts[(ts.cond == 1) & ts.family.isin(PENALTIES) & ts.task.isin(REAL)]
    plain = cv[(cv.lam == 0) & (cv.cond == 1) & cv.task.isin(REAL)]  # one row per task and arm; every arm starts from the same plain scVI fit
    assert (plain.groupby("task")[["B", "C"]].nunique() == 1).all().all()
    plain = plain.groupby("task")[["B", "C"]].first()
    assert len(ts) == len(REAL) * len(PENALTIES) and len(plain) == len(REAL)
    d = ts.assign(dB=ts.B.values - plain.B.loc[ts.task].values, dC=ts.C.values - plain.C.loc[ts.task].values)
    assert ((0.4 * d.dB + 0.6 * d.dC - d.S_minus_plain_scvi).abs() < 1e-12).all()
    no_batch_gain = d[d.dB <= 0]
    r3 = lambda x: round(float(x), 3) + 0.0  # + 0.0 turns -0.0 into 0.0
    per_task = {t: {"batch_diff_min": r3(g.dB.min()), "batch_diff_max": r3(g.dB.max()),
                    "bio_diff_min": r3(g.dC.min()), "bio_diff_max": r3(g.dC.max())}
                for t, g in d.groupby("task")}
    return {
        "n_combinations": int(len(d)),
        "n_batch_higher": int((d.dB > 0).sum()),
        "n_batch_not_higher": int(len(no_batch_gain)),
        "tasks_batch_not_higher": sorted(no_batch_gain.task.unique()),
        "n_tasks_batch_not_higher": int(no_batch_gain.task.nunique()),
        "n_batch_not_higher_on_pancreas": int((no_batch_gain.task == "pancreas").sum()),
        "n_bio_higher": int((d.dC > 0).sum()),
        "n_both_higher": int(((d.dB > 0) & (d.dC > 0)).sum()),
        "per_task": per_task,
    }


def main(out=DATA / "placement_components.json"):
    res = numbers(pd.read_csv(DATA / "transfer_strength.csv"), pd.read_csv(DATA / "curves.csv"))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":  # pragma: no cover  # command-line entry; main() is tested
    main()
