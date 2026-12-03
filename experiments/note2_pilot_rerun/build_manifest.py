#!/usr/bin/env python
"""Build the run list, strength windows and job tag lists for the Supplementary Note 2 pilot reruns on count-only data.

Plain words: three pilots are refitted on the count-only input files (experiment `CR` of manifests/count_refit.tsv is the
template of every row).  Two of them (posterior sample, standardised input) use a window of three penalty strengths per
(method, decoder) on the immune task; the window is set by pre-registered rule R4 (scripts/prereg_rules.py, `r4_stage`),
applied unchanged to the count-only sweep scores in place of the original A1 scores.  The third (standardised latent) refits
MMD and Sinkhorn at every strength of the count-only grid.  No fit or score is made here.
Usage: python build_manifest.py [OUT_DIR] [--data-dir D]      (OUT_DIR defaults to this folder; output is deterministic)
See README.md.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import build_count_refit_manifest as CR  # noqa: E402  (read, tag)
import prereg_rules as P  # noqa: E402  (rule R4, fmt_lam, sha256, outcomes, ...)

DATA = "/home/kendall/experiment_data/wasserstein-critic-deconfounding"   # folder D: count-only scores and failures
SCORES, FAILURES = "count_refit/scores", "count_refit/failures.csv"        # inside D
R1_RECORD = "docs/prereg/r1_record.json"
MANIFEST = "manifests/count_refit.tsv"
MINUTES = "experiments/count_refit/fit_minutes.csv"
OWN = "experiments/note2_pilot_rerun/manifest.tsv"                          # excluded from the used-tag check
# one new experiment code per pilot, and one for the extension fits (none is used in any manifest of the repository)
SAMPLE, STD_INPUT, STD_LATENT, EXT = "N2S", "N2Z", "N2L", "N2E"
PILOTS = (SAMPLE, STD_INPUT, STD_LATENT)
N_ROWS = {SAMPLE: 54, STD_INPUT: 90, STD_LATENT: 132}
SEEDS = ["100", "101", "102"]
CONDS = ["1", "0"]                                    # 1 = batch-conditioned decoder, 0 = unconditioned
SAMPLE_ARMS = ["discriminator", "reference", "pooled"]
STD_ARMS = SAMPLE_ARMS + ["mmd", "sinkhorn"]
LATENT_ARMS, LATENT_TASKS = ["mmd", "sinkhorn"], ["pancreas", "immune"]
WINDOW_TASK = "immune"
COLLAPSED = ("pancreas", "sinkhorn", "30000")         # the setting that collapsed before: in the quick test
N_LISTS, BALANCE = 4, 0.1                             # P1-P4, lane minutes within 10% of each other


def key(task, cond, arm):
    return f"{task}|{cond}|{arm}"


# ---- scores and rule R4 --------------------------------------------------------------------------------------------
def read_scores(data, tags):
    """One-row score CSVs by the csv module (the pandas C parser has crashed on the quoted JSON column)."""
    rows, files = [], []
    for t in tags:
        files.append(f"{SCORES}/{t}.csv")
        with open(os.path.join(data, files[-1]), newline="") as f:
            r = list(csv.DictReader(f))
        P._require(len(r) == 1, f"{files[-1]}: {len(r)} rows, expected 1")
        rows.append(r[0])
    S = pd.DataFrame(rows)
    need = ["tag", "kbet_seed"] + P.BATCH_METRICS + P.BIO_METRICS
    P._require(not [c for c in need if c not in S.columns], f"score files lack columns {[c for c in need if c not in S.columns]}")
    for c in ["kbet_seed"] + P.BATCH_METRICS + P.BIO_METRICS:
        S[c] = pd.to_numeric(S[c], errors="raise")
    return S, files


def check_base_grids(out, r1):
    """The R1 base grid of each (family, decoder) is the committed R1 record's `a1_grid`.  Every count-only strength must lie
    on it or within the rule's extension steps beyond its edges; points of the base grid the sweep lacks are allowed."""
    ext = P.R4_MAX_ROUNDS * P.R4_EXT_POINTS
    for (c, arm), g in out[out.arm.isin(P.ADV_ARMS)].groupby(["cond_i", "arm"]):
        base = r1["families"][f"{P.FAMILY_OF[arm]}|{c}"]["a1_grid"]
        ok = base + P.lam_beyond(min(base), -1, ext) + P.lam_beyond(max(base), +1, ext)
        off = sorted({v for v in g.lamf if not any(math.isclose(v, b, rel_tol=1e-9) for b in ok)})
        P._require(not off, f"cond={c} {arm}: strengths {off} are neither on the R1 base grid {base} nor within {ext} rule steps of it")


def sweep_rows(M):
    """Count-only sweep rows the window rule reads: experiment CR of the window task, seeds 100-102, scVI 'none' and every
    adversarial arm (all enter b_common, as the rule defines)."""
    return M[(M.experiment == "CR") & (M.task == WINDOW_TASK) & M.seed.isin(SEEDS) & M.arm.isin(["none"] + list(P.ADV_ARMS))]


def apply_r4(M, S, F, r1):
    """Rule R4 stage a1 on the count-only sweep, with experiment CR relabelled A1 in memory because the rule reads that code."""
    out = P.outcomes(sweep_rows(M).assign(experiment="A1"), S, F, ["A1"])
    check_base_grids(out, r1)
    need = {key(WINDOW_TASK, c, a) for c in CONDS for a in STD_ARMS}      # the cells whose strengths the pilot rows use
    return P.r4_stage(out, "a1", r1, need=need)


def windows(r4):
    """Window of every cell and the extension fits the rule asks for.
    status 'extend' (matched strength on a grid edge, rule rounds left): the window is provisional: the edge strength, its inner
    neighbour and the extension strength.  Rounds used up (SI-45): the window is final, with the next strength beyond the
    edge, and the default setting is fitted there too (prereg_rules.default_half_extensions).  Each extension fit is the
    default setting (posterior mean, unstandardised) at that strength, template = the edge row with only the strength changed."""
    win = {k: dict(lo=c["lo"], matched=c["matched"], hi=c["hi"], provisional=False) for k, c in r4["cells"].items()}
    ext = []
    for kind, specs in (("extension", r4["extensions"]), ("default_half", P.default_half_extensions(r4))):
        for s in specs:
            w = win[key(s["task"], s["cond"], s["arm"])]
            ext.append(dict(kind=kind, task=s["task"], cond=s["cond"], arm=s["arm"], lam=s["lam"], edge_lam=w["matched"]))
            w["lo" if s["lam"] < w["matched"] else "hi"] = s["lam"]
            w["provisional"] = kind == "extension"
    return win, ext


# ---- rows ----------------------------------------------------------------------------------------------------------
def pick(M, task, arm, cond, lam, seed):
    """The one row of M for this (task, arm, decoder, strength (numeric match), seed)."""
    m = M[(M.task == task) & (M.arm == arm) & (M.cond == str(cond)) & (pd.to_numeric(M.lam) == float(lam)) & (M.seed == str(seed))]
    P._require(len(m) == 1, f"{len(m)} template rows for {task} {arm} cond={cond} lam={lam} seed={seed}, need exactly 1")
    return m.iloc[0]


def derive(src, experiment, **changes):
    r = src.copy()
    r["experiment"] = experiment
    for k, v in changes.items():
        r[k] = v
    r["tag"] = CR.tag(r)
    return r


def build_rows(M, win, ext):
    """(pilot rows, extension rows); every row is its template row with only tag, experiment and adv_input/zstd (extension
    rows: lam) changed.  Templates at an extension strength are the edge row with only the strength changed."""
    M = M[M.experiment == "CR"]
    cols = list(M.columns)
    ext_rows = [derive(pick(M, e["task"], e["arm"], e["cond"], e["edge_lam"], s), EXT, lam=P.fmt_lam(e["lam"]))
                for e in ext for s in SEEDS]
    T = pd.concat([M, pd.DataFrame(ext_rows, columns=cols).assign(experiment="CR")], ignore_index=True)
    rows = []
    for code, arms, setting in ((SAMPLE, SAMPLE_ARMS, dict(adv_input="sample", zstd="0")),
                                (STD_INPUT, STD_ARMS, dict(adv_input="mean", zstd="1"))):
        for arm in arms:
            for c in CONDS:
                w = win[key(WINDOW_TASK, c, arm)]
                for lam in (w["lo"], w["matched"], w["hi"]):
                    rows += [derive(pick(T, WINDOW_TASK, arm, c, lam, s), code, **setting) for s in SEEDS]
    for task in LATENT_TASKS:
        for arm in LATENT_ARMS:
            grid = sorted(set(M[(M.task == task) & (M.arm == arm) & (M.cond == "1")].lam), key=float)
            for lam in grid:
                rows += [derive(pick(M, task, arm, 1, lam, s), STD_LATENT, adv_input="mean", zstd="1") for s in SEEDS]
    return pd.DataFrame(rows, columns=cols), pd.DataFrame(ext_rows, columns=cols)


def used_tags():
    """Every tag in any tab-separated file of the repository that has a `tag` column: manifests/, experiments/, scripts/, legacy/,
    docs/ ... (this folder's own manifest excluded; hidden folders such as .git are skipped)."""
    own, used = os.path.join(ROOT, OWN), set()
    for folder, subs, files in os.walk(ROOT):
        subs[:] = sorted(s for s in subs if not s.startswith("."))
        for f in sorted(files):
            p = os.path.join(folder, f)
            if f.endswith(".tsv") and p != own:
                m = pd.read_csv(p, sep="\t", comment="#", dtype=str, keep_default_na=False)
                used |= set(m.tag) if "tag" in m.columns else set()
    return used


# ---- job tag lists -------------------------------------------------------------------------------------------------
def lane_minutes(rows):
    """Measured count-only fit minutes of each row (experiments/count_refit/fit_minutes.csv: method x task)."""
    m = pd.read_csv(os.path.join(ROOT, MINUTES), index_col=0)
    return {t: float(m.loc[a, k]) for t, a, k in zip(rows.tag, rows.arm, rows.task)}


def split(pilot, provisional):
    """Four lists P1-P4 of tags that partition the pilot rows, balanced by lane minutes (largest row first to the lightest
    list); every row of a provisional cell goes in P4, which is submitted last.  Returns (lists in manifest order, loads)."""
    cost = lane_minutes(pilot)
    load, side = [0.0] * N_LISTS, {t: N_LISTS - 1 for t in provisional}
    load[-1] = sum(cost[t] for t in provisional)
    order = {t: i for i, t in enumerate(pilot.tag)}
    for t in sorted(set(pilot.tag) - set(provisional), key=lambda t: (-cost[t], order[t])):
        side[t] = load.index(min(load))
        load[side[t]] += cost[t]
    P._require(max(load) - min(load) <= BALANCE * max(load), f"P1-P4 lane minutes {load} differ by more than {BALANCE:.0%}")
    return [[t for t in pilot.tag if side[t] == j] for j in range(N_LISTS)], load


def quick_test(pilot, ext, win):
    """Seed 100: for each (pilot, method) on immune the conditioned-decoder row at the matched strength, standardised Sinkhorn
    on pancreas at its collapsing strength, and every extension fit."""
    def row(code, task, arm, lam):
        m = pilot[(pilot.experiment == code) & (pilot.task == task) & (pilot.arm == arm) & (pilot.cond == "1")
                  & (pd.to_numeric(pilot.lam) == float(lam)) & (pilot.seed == SEEDS[0])]
        P._require(len(m) == 1, f"quick test: {len(m)} rows for {code} {task} {arm} lam={lam}")
        return m.tag.iloc[0]
    matched = lambda arm: win[key(WINDOW_TASK, 1, arm)]["matched"]
    tags = [row(SAMPLE, WINDOW_TASK, a, matched(a)) for a in SAMPLE_ARMS] + \
           [row(STD_INPUT, WINDOW_TASK, a, matched(a)) for a in STD_ARMS] + \
           [row(STD_LATENT, WINDOW_TASK, a, matched(a)) for a in LATENT_ARMS] + \
           [row(STD_LATENT, COLLAPSED[0], COLLAPSED[1], COLLAPSED[2])]
    return tags + list(ext.tag)


# ---- record --------------------------------------------------------------------------------------------------------
def sha(rel):
    """Repo-relative path and sha256 of a repository input (relative, so the record is the same in every copy of the repository)."""
    return dict(path=rel, sha256=P.sha256(os.path.join(ROOT, rel)))


def record(r4, win, ext, r1_path, score_files, data):
    used = {SAMPLE: SAMPLE_ARMS, STD_INPUT: STD_ARMS}
    cells = {}
    for k, c in r4["cells"].items():
        w, t = win[k], r4["targets"][f"{c['task']}|{c['cond']}"]
        flags = list(c["flags"]) + [f"provisional_{s}: {s} = {P.fmt_lam(w[s])} is an extension fit ({EXT}), not yet scored; "
                                    f"rerun rule R4 after it is scored" for s in ("lo", "hi") if w["provisional"] and w[s] != c[s]]
        cells[k] = dict(task=c["task"], cond=c["cond"], arm=c["arm"], b0=t["b0"], b_common=t["b_common"], bstar=t["bstar"],
                        matched=w["matched"], lo=w["lo"], hi=w["hi"], matched_B=c["matched_B"], distance=c["distance"],
                        provisional=w["provisional"], flags=flags,
                        pilots=[code for code, arms in used.items() if c["arm"] in arms])
    return dict(
        rule="R4", stage="a1 rule applied to the count-only sweep (experiment CR relabelled A1 in memory)",
        task=WINDOW_TASK, seeds=SEEDS, status=r4["status"], data_dir=data,
        r1_base_grid_choice=f"{r1_path}: the committed R1 record's a1_grid per (family, decoder) is the base grid; the count-only "
                            "sweep copies the original A1 rows, so its extra strengths are the original rule extensions",
        r1_base_grid={k: v["a1_grid"] for k, v in json.load(open(os.path.join(ROOT, r1_path)))["families"].items()},
        extension_code=EXT, extensions=[dict(e, rows=len(SEEDS), experiment=EXT) for e in ext],
        targets=r4["targets"], cells=cells,
        inputs=dict(manifest=sha(MANIFEST), failures=dict(path=FAILURES, sha256=P.sha256(os.path.join(data, FAILURES))),
                    r1_record=sha(r1_path),
                    scores=[dict(path=f, sha256=P.sha256(os.path.join(data, f))) for f in score_files]),
        constants=P.constants())


def write_tsv(df, path):
    with open(path, "w") as f:
        f.write("# Supplementary Note 2 pilots on count-only data: built by experiments/note2_pilot_rerun/build_manifest.py; "
                "see README.md\n")
        df.to_csv(f, sep="\t", index=False, lineterminator="\n")


def main(out, data=DATA):
    M = CR.read(os.path.join(ROOT, MANIFEST))
    r1 = P.read_record(os.path.join(ROOT, R1_RECORD), "R1")
    F = P.read_failures(os.path.join(data, FAILURES))
    S, files = read_scores(data, [t for t in sweep_rows(M).tag if t not in set(F.tag)])
    r4 = apply_r4(M, S, F, r1)
    win, ext_specs = windows(r4)
    pilot, ext = build_rows(M, win, ext_specs)
    P._require(pilot.experiment.value_counts().to_dict() == N_ROWS, f"pilot rows {pilot.experiment.value_counts().to_dict()} != {N_ROWS}")
    new = pd.concat([pilot, ext], ignore_index=True)
    P._require(not new.tag.duplicated().any() and not set(new.tag) & used_tags(), "a new tag repeats a tag already in a manifest")
    provisional = [t for t, e, a, c in zip(pilot.tag, pilot.experiment, pilot.arm, pilot.cond)
                   if e != STD_LATENT and win[key(WINDOW_TASK, c, a)]["provisional"]]
    lists, load = split(pilot, provisional)
    tags = dict(T=quick_test(pilot, ext, win), **{f"P{j + 1}": t for j, t in enumerate(lists)})
    os.makedirs(os.path.join(out, "tags"), exist_ok=True)
    write_tsv(new, os.path.join(out, "manifest.tsv"))
    with open(os.path.join(out, "window_record.json"), "w") as f:
        json.dump(P._clean(record(r4, win, ext_specs, R1_RECORD, files, data)), f, indent=1, sort_keys=True, allow_nan=False)
        f.write("\n")
    for name, t in tags.items():
        with open(os.path.join(out, "tags", name + ".tags"), "w") as f:
            f.write("".join(x + "\n" for x in t))
    print("rows", new.experiment.value_counts().to_dict(), "| R4", r4["status"], "| extension rows", len(ext),
          "| P1-P4 lane minutes", load)


if __name__ == "__main__":  # pragma: no cover  # command-line entry
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=HERE)
    ap.add_argument("--data-dir", default=DATA)
    a = ap.parse_args()
    main(a.out, a.data_dir)
