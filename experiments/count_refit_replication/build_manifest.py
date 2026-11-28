#!/usr/bin/env python
"""Build the run list, job tag files and committed predictions for the tuned-strength replication.

Every penalty is refit at the strength tuned on training seeds 100-102, on new seeds 0-4, together with conditioned
scVI ("none"), to see how much of the tuned gain over conditioned scVI survives.  No fit or score is made here.
Usage: python build_manifest.py [OUT_DIR]      (OUT_DIR defaults to this folder; output is deterministic)
Inputs are read from git objects of this repository, pinned by commit (see README.md).
"""
import io
import os
import subprocess
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import build_count_refit_manifest as CR  # noqa: E402  (tag, read, RNA, PEN)
import prereg_rules as P  # noqa: E402  (read_manifest, extension_rows, fmt_lam, sha256)

REFRESH = "a21389f8771adb85f3b394c8862b1e0acd91feb2"    # local/refit-refresh: tuned strengths, earlier replication scores
SWEEP = "a475ea3570bc92dcc27a1f62c60b5d1a4cbe52b7"      # local/sweep-replication: A1 design, earlier replication runs
X1_DESIGN = "2168d758c11a4707ff9f989e9219dd5ff66f74de"  # committed X1 design manifest (sha256 starts 034403eb)
X1_PATH = "manifests/paper_manifest_stock_pilot_u5_b10_v3.x1_sinkhorn_redo.tsv"
A1_PATHS = ["manifests/paper_manifest_stock_pilot_u5_b10_v3.tsv", "manifests/paper_manifest_stock_pilot_u5_b10_v3.pilot5.tsv"]
REP_PATHS = ["manifests/sweep_replication_x1.tsv", "manifests/sweep_replication_ext1.tsv"]
FIG = "paper/figure_data/"
OTHER = ["atac_large", "atac_small", "sim1", "sim2"]    # ATAC and simulation tasks
TASKS = CR.RNA + OTHER
SEEDS = [str(s) for s in range(5)]
SIM_ARMS = {"JS discriminator": "discriminator", "Reference critic": "reference", "Pooled critic": "pooled",
            "Barycenter critic": "barycenter", "MMD": "mmd", "Sinkhorn": "sinkhorn"}
# every column of a manifest row except tag, experiment and seed
SAME = ["task", "counts", "arm", "lam", "n_critic", "adv_input", "zstd", "cond", "decoder", "n_latent", "n_layers",
        "n_hidden", "likelihood", "batch_size", "max_epochs", "train_size", "reference", "extra"]


def git_show(commit, path):
    return subprocess.run(["git", "-C", ROOT, "show", f"{commit}:{path}"], capture_output=True, check=True).stdout


def git_tsv(commit, path):
    return pd.read_csv(io.BytesIO(git_show(commit, path)), sep="\t", comment="#", dtype=str, keep_default_na=False)


def git_csv(commit, path):
    return pd.read_csv(io.BytesIO(git_show(commit, path)), float_precision="round_trip")


def pick(df, task, arm, lam, seed=None):
    """Rows of one (task, arm), cond 1, at strength lam (numeric match), optionally one seed."""
    m = (df.task == task) & (df.arm == arm) & (df.cond.astype(str) == "1") & (pd.to_numeric(df.lam) == float(lam))
    return df[m] if seed is None else df[m & (df.seed.astype(str) == seed)]


def tuned():
    """Tuned strength, selection score and gain over conditioned scVI for each of the 48 (task, penalty) pairs."""
    t = git_csv(REFRESH, FIG + "transfer_strength.csv")
    t = t[(t.cond == 1) & t.family.isin(CR.PEN) & t.task.isin(CR.RNA + OTHER[:2])]
    t = t[["task", "family", "best_lam", "best_S", "best_S_minus_plain_scvi"]].drop_duplicates()
    real = pd.DataFrame(dict(task=t.task, arm=t.family, lam=t.best_lam, kind="real", gain_tuning=t.best_S_minus_plain_scvi, S_tuning=t.best_S))
    s = git_csv(REFRESH, FIG + "simulation_tuned.csv")
    s = s[(s.cond == 1) & s.method.isin(SIM_ARMS) & s.task.isin(OTHER[2:])]
    sim = pd.DataFrame(dict(task=s.task, arm=s.method.map(SIM_ARMS), lam=s.setting, kind="sim", gain_tuning=s.S_minus_scvi, S_tuning=s.S))
    p = pd.concat([real, sim], ignore_index=True)
    assert len(p) == 48 and not p[["task", "arm"]].duplicated().any(), "need one tuned strength for each of 6 penalties on 8 tasks"
    p["lam"] = [P.fmt_lam(x) for x in p.lam]
    return p.set_index(["task", "arm"]).loc[[(t, a) for t in TASKS for a in CR.PEN]].reset_index()


def rna_rows(pred, M):
    """RNA tasks: the count_refit.tsv row (cond 1, seed 100) of each penalty at its tuned strength and of 'none', seeds 0-4."""
    out = []
    for task in CR.RNA:
        lams = dict(pred[pred.task == task][["arm", "lam"]].itertuples(index=False), none="0")
        for arm in ["none"] + CR.PEN:
            src = pick(M, task, arm, lams[arm], "100")
            assert len(src) == 1 and CR.tag(src.iloc[0]) == src.tag.iloc[0], f"count_refit.tsv: need one seed-100 row for {task} {arm} lam {lams[arm]}"
            for s in SEEDS:
                r = src.iloc[0].copy()
                r["seed"] = s
                r["tag"] = CR.tag(r)
                out.append(r)
    return pd.DataFrame(out)


def reused_fits(pred, A1, R):
    """Earlier replication fits (cond 1) at the tuned strength, or conditioned scVI, with all seeds 0-4 and the A1 row's inputs."""
    sc = git_csv(REFRESH, FIG + "replication_metric_scores.csv")
    keys = [(r.task, r.arm, r.lam) for r in pred[pred.task.isin(OTHER)].itertuples()] + [(t, "none", "0") for t in OTHER]
    out = []
    for task, arm, lam in keys:
        got = pick(sc, task, arm, lam)
        if sorted(got.seed.astype(str)) != SEEDS:
            continue
        rows = R[R.tag.isin(got.tag)]
        a1 = pick(A1, task, arm, lam, "100")
        assert len(rows) == 5 and len(a1) == 1 and (rows[SAME] == a1.iloc[0][SAME]).all().all(), \
            f"{task} {arm} lam {lam}: earlier fits are not 5 seeds with the A1 row's inputs"
        out.append(rows[["tag", "task", "arm", "lam", "cond", "seed", "source"]])
    return pd.concat(out, ignore_index=True)


def other_rows(pred, S, A1, fitted):
    """ATAC and simulation settings without 5 earlier seeds: the committed X1 rows, else built by extension_rows as
    experiments/sweep_replication/extension_rows.py did; every column but tag, experiment and seed equals the A1 row."""
    out = []
    for r in pred[pred.task.isin(OTHER)].itertuples():
        if (r.task, r.arm) in fitted:
            continue
        sel = pick(S[S.experiment == "X1"], r.task, r.arm, r.lam)
        if not len(sel):
            sel = P.extension_rows(S, [dict(experiment="X1", task=r.task, cond=1, arm=r.arm, lam=float(r.lam))])
        a1 = pick(A1, r.task, r.arm, r.lam, "100")
        assert sorted(sel.seed) == SEEDS and len(a1) == 1 and (sel[SAME] == a1.iloc[0][SAME]).all().all(), \
            f"{r.task} {r.arm} lam {r.lam}: X1 rows are not 5 seeds with the A1 row's inputs"
        out.append(sel)
    return pd.concat(out, ignore_index=True)


def split_rna(rna):
    """Two job lists (R1, R2) of whole (task, arm) blocks, largest first to the lighter list; with their lane minutes."""
    m = pd.read_csv(os.path.join(ROOT, "experiments/count_refit/fit_minutes.csv"), index_col=0)
    cost = {k: float(m.loc[k[1], k[0]]) * len(g) for k, g in rna.groupby(["task", "arm"])}
    load, side = [0.0, 0.0], {}
    for k in sorted(cost, key=lambda k: (-cost[k], k)):
        side[k] = load.index(min(load))
        load[side[k]] += cost[k]
    assert abs(load[0] - load[1]) <= 0.1 * max(load), f"R1/R2 lane minutes {load} differ by more than 10%"
    mine = [side[k] for k in zip(rna.task, rna.arm)]
    return [rna.tag[[s == j for s in mine]] for j in (0, 1)], load


def write(df, path):
    df.to_csv(path, sep="\t" if path.endswith(".tsv") else ",", index=False, lineterminator="\n")


def main(out):
    pred = tuned()
    with tempfile.TemporaryDirectory() as d:   # the committed X1 design manifest, read with the pinned run code's reader
        p = os.path.join(d, "x1_design.tsv")
        with open(p, "wb") as f:
            f.write(git_show(X1_DESIGN, X1_PATH))
        assert P.sha256(p).startswith("034403eb"), "X1 design manifest is not the pinned file"
        S, _ = P.read_manifest(p)
    A1 = pd.concat([git_tsv(SWEEP, p) for p in A1_PATHS], ignore_index=True)
    A1 = A1[A1.experiment == "A1"]
    R = pd.concat([git_tsv(SWEEP, p).assign(source=f"{SWEEP[:7]}:{p}") for p in REP_PATHS], ignore_index=True)
    M = CR.read(os.path.join(ROOT, "manifests/count_refit.tsv"))
    reused = reused_fits(pred, A1, R)
    rna = rna_rows(pred, M[M.experiment == "CR"])
    new = pd.concat([rna, other_rows(pred, S, A1, set(zip(reused.task, reused.arm)))], ignore_index=True)[list(M.columns)]
    used = set(M.tag) | set(A1.tag) | set(R.tag)
    assert len(new) == 240 and len(reused) == 40 and not new.tag.duplicated().any() and not set(new.tag) & used, \
        "run list: need 240 new rows, 40 reused fits, and no tag already fitted"
    fits = pd.concat([new.assign(origin="new"), reused.assign(origin="reused")], ignore_index=True)[["tag", "task", "arm", "lam", "seed", "origin"]]
    (r1, r2), load = split_rna(rna)
    seed0 = new[new.seed == "0"]
    tags = {"R1": r1, "R2": r2,
            "R3": new[new.task.isin(["atac_large", "sim2"])].tag, "W1": new[new.task.isin(["atac_small", "sim1"])].tag,
            "T": seed0[seed0.task.isin(["immune_hum_mou", "atac_large"])].tag, "T_local": seed0[seed0.task == "atac_small"].tag}
    os.makedirs(os.path.join(out, "tags"), exist_ok=True)
    for name, df in (("manifest_new.tsv", new), ("reused.tsv", reused), ("fits_all.tsv", fits), ("predictions.csv", pred)):
        write(df, os.path.join(out, name))
    for name, t in tags.items():
        with open(os.path.join(out, "tags", name + ".tags"), "w") as f:
            f.write("".join(x + "\n" for x in t))
    print("new rows by task", new.groupby("task").size().to_dict(), "| reused fits", len(reused), "| R1/R2 lane minutes", load)


if __name__ == "__main__":  # pragma: no cover  # command-line entry
    main(sys.argv[1] if len(sys.argv) > 1 else HERE)
