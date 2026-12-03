"""Tests for the Supplementary Note 2 pilot reruns on count-only data: run list, strength windows, tag lists, job commands."""
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "experiments/note2_pilot_rerun"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bm = load("n2p_build_manifest", FOLDER / "build_manifest.py")
pc = load("n2p_prod_command", ROOT / "cluster/jhpce/prod_command.py")
FREE = ["task", "counts", "arm", "lam", "n_critic", "cond", "decoder", "n_latent", "n_layers", "n_hidden", "likelihood",
        "batch_size", "max_epochs", "train_size", "seed", "reference", "extra"]   # every column but tag, experiment, adv_input, zstd
# strengths of the window per (method, decoder) that rule R4 gives on the count-only immune scores (pinned values)
WINDOWS = {("discriminator", "0"): ["0.03", "0.1", "0.3"], ("discriminator", "1"): ["30", "100", "300"],
           ("reference", "0"): ["1000", "3000", "10000"], ("reference", "1"): ["0.03", "0.1", "0.3"],
           ("pooled", "0"): ["0.3", "1", "3"], ("pooled", "1"): ["0.1", "0.3", "1"],
           ("mmd", "0"): ["10", "30", "100"], ("mmd", "1"): ["3", "10", "30"],
           ("sinkhorn", "0"): ["10", "30", "100"], ("sinkhorn", "1"): ["1", "3", "10"]}


def tsv(path):
    return pd.read_csv(path, sep="\t", comment="#", dtype=str, keep_default_na=False)


def keys(df, cols=FREE):
    return set(map(tuple, df[cols].to_numpy()))


def test_build_reproduces_committed_files_and_matches_spec(tmp_path):
    bm.main(str(tmp_path))
    built = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file())
    assert built == ["manifest.tsv", "tags/P1.tags", "tags/P2.tags", "tags/P3.tags", "tags/P4.tags", "tags/T.tags",
                     "window_record.json"]
    for f in built:
        assert (tmp_path / f).read_bytes() == (FOLDER / f).read_bytes(), f"{f} differs from the committed file"

    old, new = tsv(ROOT / "manifests/count_refit.tsv"), tsv(tmp_path / "manifest.tsv")
    assert list(new.columns) == list(old.columns)
    assert new.experiment.value_counts().to_dict() == dict(N2S=54, N2Z=90, N2L=132, N2E=3)
    assert not set(new.experiment) & set(old.experiment)
    used = bm.used_tags()
    outside = set(tsv(ROOT / "legacy/scvi_final_manifest.tsv").tag) | set(tsv(ROOT / "scripts/wave_manifest.tsv").tag)
    assert set(old.tag) <= used and outside <= used           # manifests outside manifests/ and experiments/ count as used too
    assert not set(new.tag) & used and not new.tag.duplicated().any()
    assert all(bm.CR.tag(r) == r["tag"] for r in new.to_dict("records"))

    # every row is its count-only template row with only tag, experiment and adv_input / zstd changed; the template of a row
    # at an extension strength is the edge row with only the strength changed
    cr, ext, pilot = old[old.experiment == "CR"], new[new.experiment == "N2E"], new[new.experiment != "N2E"]
    no_lam = [c for c in FREE if c != "lam"]
    edge = cr[(cr.task == "immune") & (cr.arm == "reference") & (cr.cond == "0") & (cr.lam == "3000")]
    assert set(ext.lam) == {"10000"} and sorted(ext.seed) == ["100", "101", "102"]
    assert keys(ext, no_lam) == keys(edge, no_lam) and set(ext.adv_input) == {"mean"} and set(ext.zstd) == {"0"}
    assert keys(pilot) <= keys(cr) | keys(ext)
    for code, setting in dict(N2S=("sample", "0"), N2Z=("mean", "1"), N2L=("mean", "1")).items():
        g = pilot[pilot.experiment == code]
        assert set(zip(g.adv_input, g.zstd)) == {setting}

    # windows: 3 strengths per (method, decoder), 3 seeds; the standardised-latent pilot has the whole count-only grid
    for code, arms in dict(N2S=bm.SAMPLE_ARMS, N2Z=bm.STD_ARMS).items():
        g = pilot[pilot.experiment == code]
        assert set(g.task) == {"immune"} and set(g.arm) == set(arms)
        for (arm, cond), lams in g.groupby(["arm", "cond"]).lam:
            assert sorted(set(lams), key=float) == WINDOWS[arm, cond] and len(lams) == 9
    lat = pilot[pilot.experiment == "N2L"]
    assert set(lat.cond) == {"1"} and set(lat.seed) == {"100", "101", "102"}
    for (task, arm), g in lat.groupby(["task", "arm"]):
        grid = cr[(cr.task == task) & (cr.arm == arm) & (cr.cond == "1")].lam
        assert set(g.lam) == set(grid) and len(g) == 3 * len(set(grid))

    # tag lists: P1-P4 partition the pilot rows, lane minutes within 10%, provisional rows in P4; quick test T
    tags = {n: (tmp_path / "tags" / f"{n}.tags").read_text().split() for n in ("T", "P1", "P2", "P3", "P4")}
    allp = sum((tags[f"P{i}"] for i in range(1, 5)), [])
    assert sorted(allp) == sorted(pilot.tag) and len(allp) == 276
    minutes = pd.read_csv(ROOT / "experiments/count_refit/fit_minutes.csv", index_col=0)
    by_tag = new.set_index("tag")
    load_ = [sum(minutes.loc[by_tag.arm[t], by_tag.task[t]] for t in tags[f"P{i}"]) for i in range(1, 5)]
    assert max(load_) - min(load_) <= 0.1 * max(load_) and sum(load_) == 12996
    prov = pilot[(pilot.experiment.isin(["N2S", "N2Z"])) & (pilot.arm == "reference") & (pilot.cond == "0")]
    assert len(prov) == 18 and set(prov.tag) <= set(tags["P4"])
    t = by_tag.loc[tags["T"]]
    assert len(t) == 14 and set(t.seed[t.experiment != "N2E"]) == {"100"} and sorted(t.index[t.experiment == "N2E"]) == sorted(ext.tag)
    quick = t[t.experiment != "N2E"]
    assert sorted(zip(quick.experiment, quick.task, quick.arm, quick.cond)) == sorted(
        [("N2S", "immune", a, "1") for a in bm.SAMPLE_ARMS] + [("N2Z", "immune", a, "1") for a in bm.STD_ARMS]
        + [("N2L", "immune", a, "1") for a in bm.LATENT_ARMS] + [("N2L", "pancreas", "sinkhorn", "1")])
    assert quick.lam[quick.task == "pancreas"].tolist() == ["30000"]
    imm = quick[quick.task == "immune"]          # the matched (middle) strength of the conditioned decoder
    assert all(lam == WINDOWS[arm, "1"][1] for arm, lam in zip(imm.arm, imm.lam))

    # window record
    rec = json.loads((tmp_path / "window_record.json").read_text())
    assert rec["status"] == "extend" and len(rec["cells"]) == 12
    assert [(e["task"], e["cond"], e["arm"], e["lam"], e["edge_lam"], e["kind"], e["rows"], e["experiment"]) for e in rec["extensions"]] == [
        ("immune", 0, "reference", 10000.0, 3000.0, "extension", 3, "N2E")]
    for k, c in rec["cells"].items():
        assert c["lo"] < c["matched"] < c["hi"] and c["provisional"] == (k == "immune|0|reference")
        assert c["bstar"] == pytest.approx(c["b0"] + 0.5 * (c["b_common"] - c["b0"]), abs=1e-12)
        if c["pilots"]:                           # cells whose strengths pilot rows use
            assert [bm.P.fmt_lam(x) for x in (c["lo"], c["matched"], c["hi"])] == WINDOWS[c["arm"], str(c["cond"])]
    assert rec["cells"]["immune|0|reference"]["flags"] and rec["targets"]["immune|0"]["bstar"] == pytest.approx(0.5350061651169047, abs=1e-12)
    scores = rec["inputs"]["scores"]
    assert (rec["inputs"]["manifest"]["path"], rec["inputs"]["r1_record"]["path"]) == ("manifests/count_refit.tsv", "docs/prereg/r1_record.json")
    assert str(ROOT) not in (tmp_path / "window_record.json").read_text()      # no path of this copy of the repository: same bytes everywhere
    assert len(scores) == 387 and rec["inputs"]["manifest"]["sha256"] == hashlib.sha256((ROOT / "manifests/count_refit.tsv").read_bytes()).hexdigest()
    s0 = Path(rec["data_dir"]) / scores[0]["path"]
    assert scores[0]["sha256"] == hashlib.sha256(s0.read_bytes()).hexdigest() and scores[0]["path"].endswith(".csv")


GRID = ["0.1", "0.3", "1", "3"]


def synthetic_manifest():
    """Count-only-style rows for immune and pancreas: every arm, decoder, strength of GRID and seed."""
    M = bm.CR.read(ROOT / "manifests/count_refit.tsv")
    base, rows = M[M.experiment == "CR"].iloc[0], []
    for task in ("immune", "pancreas"):
        for arm in bm.STD_ARMS:
            for cond in "01":
                for lam in GRID:
                    for seed in bm.SEEDS:
                        r = base.copy()
                        r["task"], r["arm"], r["cond"], r["lam"], r["seed"] = task, arm, cond, lam, seed
                        r["tag"] = bm.CR.tag(r)
                        rows.append(r)
    return pd.DataFrame(rows).reset_index(drop=True)


# The real windows touch only a high-edge extension; this runs the low-edge extension, the SI-45 default-half (rounds used up, final window) and an extension strength as the template of pilot rows.
# test-reason: low-edge extension and default-half paths that the real data never reaches
def test_windows_and_rows_for_low_edge_and_used_up_rounds():
    cells = {bm.key("immune", c, a): dict(task="immune", cond=c, arm=a, lo=0.1, matched=0.3, hi=1.0, flags=[])
             for c in (0, 1) for a in bm.STD_ARMS}
    cells["immune|1|mmd"].update(lo=None, matched=0.1, hi=0.3)                       # matched on the lowest strength
    cells["immune|0|sinkhorn"].update(lo=1.0, matched=3.0, hi=10.0, edge_unresolved=["hi"])   # rounds used up: next strength, no fit
    r4 = dict(rule="R4", stage="a1", cells=cells, extensions=[dict(experiment="A1", task="immune", cond=1, arm="mmd", lam=0.03)])
    win, ext = bm.windows(r4)
    assert win["immune|1|mmd"] == dict(lo=0.03, matched=0.1, hi=0.3, provisional=True)
    assert win["immune|0|sinkhorn"] == dict(lo=1.0, matched=3.0, hi=10.0, provisional=False)
    assert win["immune|1|pooled"] == dict(lo=0.1, matched=0.3, hi=1.0, provisional=False)
    assert ext == [dict(kind="extension", task="immune", cond=1, arm="mmd", lam=0.03, edge_lam=0.1),
                   dict(kind="default_half", task="immune", cond=0, arm="sinkhorn", lam=10.0, edge_lam=3.0)]

    M = synthetic_manifest()
    pilot, rows = bm.build_rows(M, win, ext)
    assert pilot.experiment.value_counts().to_dict() == dict(N2Z=90, N2S=54, N2L=48)
    assert sorted(zip(rows.arm, rows.cond, rows.lam, rows.seed, rows.experiment, rows.adv_input, rows.zstd)) == sorted(
        [("mmd", "1", "0.03", s, "N2E", "mean", "0") for s in bm.SEEDS] + [("sinkhorn", "0", "10", s, "N2E", "mean", "0") for s in bm.SEEDS])
    for lam, cond, arm in (("0.03", "1", "mmd"), ("10", "0", "sinkhorn")):     # strengths without a sweep row
        g = pilot[(pilot.experiment == "N2Z") & (pilot.arm == arm) & (pilot.cond == cond)]
        w = win[bm.key("immune", cond, arm)]
        want = sorted(bm.P.fmt_lam(w[s]) for s in ("lo", "matched", "hi"))
        assert lam in want and sorted(set(g.lam), key=float) == sorted(want, key=float) and len(g) == 9
    assert keys(pilot) <= keys(M) | keys(rows) and (pilot.task == "pancreas").sum() == 24


@pytest.mark.parametrize("case", ["off_base_grid", "unbalanced"])
def test_refusals(case):  # test-reason: a strength off the R1 base grid or an unbalanced split must stop the build, not pass silently
    if case == "off_base_grid":
        out = pd.DataFrame(dict(arm=["reference"], cond_i=[0], lamf=[1e6]))
        r1 = dict(families={"w1|0": dict(a1_grid=[0.1, 0.3, 1.0, 3.0])})
        with pytest.raises(bm.P.PreregError, match="neither on the R1 base grid"):
            bm.check_base_grids(out, r1)
    else:
        win = {bm.key("immune", c, a): dict(lo=0.1, matched=0.3, hi=1.0, provisional=False) for c in "01" for a in bm.STD_ARMS}
        pilot, _ = bm.build_rows(synthetic_manifest(), win, [])
        with pytest.raises(bm.P.PreregError, match="differ by more than"):
            bm.split(pilot, list(pilot.tag))


def test_job_commands_exclude_the_stalling_node_and_match_their_tags(tmp_path, monkeypatch, capsys):  # test-reason: only test that checks the generated job header excludes compute-172 and that each job's experiments and tasks equal what its tag list spans
    jobs = ["n2pT", "n2p1", "n2p2", "n2p3", "n2p4", "crr1"]       # crr1: an earlier job gets the same header line
    repo = tmp_path / "repo"
    for j in jobs:
        for rel in (pc.JOBS[j]["tags"], pc.JOBS[j].get("manifest", pc.MANIFEST)):
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / rel, repo / rel)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    for cmd in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "x"]):
        subprocess.run(git + cmd, check=True, capture_output=True)
    sha = subprocess.run(git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(pc, "REPO", str(repo))
    for j in jobs:
        monkeypatch.setattr(sys, "argv", ["prod_command.py", "--expected-sha", sha, "--job", j])
        pc.main()
        plan = json.loads(capsys.readouterr().out)
        assert "#SBATCH --exclude=compute-172" in plan["submit"]["command"].splitlines()
        args = dict(zip(plan["job_args"][::2], plan["job_args"][1::2]))
        m = tsv(repo / args["--manifest"])
        sel = m[m.tag.isin((repo / args["--tags-file"]).read_text().split())]
        assert len(sel) == plan["n_tags"] and set(sel.experiment) == set(args["--experiments"].split())
        assert set(sel.task) == set(args["--tasks"].split()) and args["--stage"] == pc.JOBS[j]["stage"]
    assert {"n2pT", "n2p1", "n2p2", "n2p3", "n2p4"} <= set(pc.JOBS)
