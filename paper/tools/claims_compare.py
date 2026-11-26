"""Numbers that main.tex states about Figures 2-5 and Table 1, read from the figure data of three runs (original, refit (a), refit (b)).

Reads fig_scores_points.csv, fig4_points.csv, fig5_strong_points.csv, fig5_reach_check.csv, tuned_gain_seed_noise.csv,
tuned_pairwise_penalty_gaps.csv and rescaled_score_check_summary.csv of each folder (written by the figure scripts and tools of the
same folder). Writes claims_compare.csv: one row per quantity with the line of main.tex that states it and the value in each run.
Usage: python claims_compare.py ORIG_DATA A_DATA B_DATA OUT_DIR
"""
import sys
from pathlib import Path

import pandas as pd

PEN = ["JS discriminator", "reference critic", "pooled critic", "barycenter critic", "MMD", "Sinkhorn"]
ARM = {"discriminator": "JS discriminator", "reference": "reference critic", "pooled": "pooled critic"}
RUNS = ["orig", "a", "b"]


def quantities(d):
    """{(main.tex line, quantity): value} for one figure-data folder."""
    d = Path(d)
    sc, f4, f5 = (pd.read_csv(d / f) for f in ("fig_scores_points.csv", "fig4_points.csv", "fig5_strong_points.csv"))
    reach, gain = pd.read_csv(d / "fig5_reach_check.csv"), pd.read_csv(d / "tuned_gain_seed_noise.csv")
    gap, resc = pd.read_csv(d / "tuned_pairwise_penalty_gaps.csv"), pd.read_csv(d / "rescaled_score_check_summary.csv")
    q = {}
    pa = sc[sc.panel == "a"]
    pen = pa[pa.method.isin(PEN)].S_minus_conditioned_scvi
    q[(196, "penalty cases above conditioned scVI (of 36)")] = int((pen > 0).sum())
    q[(196, "median gain")] = round(pen.median(), 3)
    q[(196, "smallest gain")] = round(pen.min(), 3)
    q[(196, "largest gain")] = round(pen.max(), 3)
    q[(196, "gains more than 2 SE above zero")] = int((gain.z > 2).sum())
    q[(196, "gains more than 2 SE below zero")] = int((gain.z < -2).sum())
    q[(196, "median SE of a gain")] = round(gain.se.median(), 3)
    for t in ("atac_large", "immune", "immune_hum_mou"):
        q[(196, f"median gain on {t}")] = round(pa[pa.method.isin(PEN) & (pa.task == t)].S_minus_conditioned_scvi.median(), 3)
    n = pa[pa.method.isin(PEN)].groupby("method").S_minus_conditioned_scvi.apply(lambda v: int((v > 0).sum()))
    q[(196, "fewest tasks above conditioned scVI for one penalty (of 6)")] = int(n.min())
    q[(196, "tasks on which all six penalties are above")] = int((pa[pa.method.isin(PEN)].groupby("task").S_minus_conditioned_scvi.min() > 0).sum())
    tools = pa[~pa.method.isin(PEN + ["conditioned scVI"])]
    w = tools.groupby("method").S_minus_conditioned_scvi.apply(lambda v: int((v > 0).sum()))
    q[(192, "most tasks above conditioned scVI for any tool (of 6)")] = int(w.max())
    for m in ("scvi-tools adversary", "Harmony, 50 PCs (default)", "Harmony, 10 dims (tuned)", "sysVI, 10 dims (tuned)",
              "Scanorama, 10 dims (tuned)", "Scanorama, 100 dims (default)", "PCA, 50 dims"):
        q[(192, f"tasks above conditioned scVI: {m}")] = int(w[m])
    q[(200, "penalty pairs within 2 SE (of 90)")] = int((gap.z.abs() <= 2).sum())
    q[(200, "penalty pairs beyond 2 SE")] = int((gap.z.abs() > 2).sum())
    q[(200, "pairs beyond 2 SE on the small ATAC task")] = int((gap[gap.task == "atac_small"].z.abs() > 2).sum())
    q[(200, "median SE of a difference")] = round(gap.se.median(), 3)
    p = f4[f4.method.isin(PEN)]
    q[(212, "penalty cases with higher batch score (of 36)")] = int((p.dB > 0).sum())
    q[(212, "median batch change")] = round(p.dB.median(), 3)
    q[(212, "median biology change")] = round(p.dC.median(), 3)
    q[(212, "cases with biology within 0.02 of zero (of 36)")] = int((p.dC.abs() <= 0.02).sum())
    q[(212, "median biology change on immune")] = round(p[p.task == "immune"].dC.median(), 3)
    q[(212, "median batch change on atac_small")] = round(p[p.task == "atac_small"].dB.median(), 3)
    q[(212, "median biology change on atac_small")] = round(p[p.task == "atac_small"].dC.median(), 3)
    q[(212, "cases with biology loss over 0.05")] = int((p.dC < -0.05).sum())
    for m in ("scvi-tools adversary", "Harmony, 50 PCs (default)"):
        t = f4[f4.method == m]
        q[(212, f"median batch change: {m}")] = round(t.dB.median(), 3)
        q[(212, f"median biology change: {m}")] = round(t.dC.median(), 3)
    pb = sc[sc.panel == "b"]
    q[(216, "unconditioned penalty cases above conditioned scVI (of 36)")] = int((pb[pb.method.isin(PEN)].S_minus_conditioned_scvi > 0).sum())
    q[(216, "median difference of unconditioned penalty cases")] = round(pb[pb.method.isin(PEN)].S_minus_conditioned_scvi.median(), 3)
    q[(216, "tasks where unconditioned scVI is above conditioned scVI")] = int((pb[pb.method == "unconditioned scVI"].S_minus_conditioned_scvi > 0).sum())
    a5, b5 = f5[f5.panel == "a"].groupby("arm").value.median(), f5[f5.panel == "b"].groupby("arm").value.median()
    for arm in ("pooled", "reference", "discriminator", "mmd", "sinkhorn", "barycenter"):
        q[(228, f"median highest batch gain: {arm}")] = round(a5[arm], 3)
    for arm, lab in ARM.items():
        q[(228, f"median biology change at the shared level: {arm}")] = round(b5[arm], 3)
        q[(228, f"tasks where {arm} loses the least biology")] = int(reach[(reach.arm == arm) & (reach.least_loss == 1)].shape[0])
    q[(228, "penalties that reach the shared level on every task")] = int((reach.groupby("arm").reaches.sum() == 6).sum())
    r = resc[resc.method.isin(["discriminator", "reference", "pooled", "barycenter", "mmd", "sinkhorn"])]
    q[(250, "penalty cases above conditioned scVI, unscaled (of 36)")] = int(r.tasks_above_unscaled.sum())
    q[(250, "penalty cases above conditioned scVI, min-max scaled (of 36)")] = int(r.tasks_above_scaled.sum())
    t = resc[~resc.method.isin(r.method)]
    q[(250, "tool-task cases gaining from scaling")] = int((t.tasks_above_scaled - t.tasks_above_unscaled).clip(lower=0).sum())
    return q


def main(dirs, out):
    cols = {r: quantities(dirs[r]) for r in RUNS}
    df = pd.DataFrame(cols)
    df.index.names = ["main_tex_line", "quantity"]
    df = df.reset_index()
    df["changed_a"] = df.orig != df.a
    df["changed_b"] = df.orig != df.b
    Path(out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out) / "claims_compare.csv", index=False)
    return df


if __name__ == "__main__":  # pragma: no cover  # command-line entry; quantities and main are tested
    main(dict(zip(RUNS, sys.argv[1:4])), sys.argv[4])
