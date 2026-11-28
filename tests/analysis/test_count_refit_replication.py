"""Tests for the tuned-strength replication: run list build, readout rule and latent check."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "experiments/count_refit_replication"


def load(name):
    spec = importlib.util.spec_from_file_location("crr_" + name, FOLDER / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bm, ro, lc = load("build_manifest"), load("readout"), load("latent_check")
# metric names are written out here on purpose: they pin the readout rule
BATCH = ["ASW_label/batch", "PCR_batch", "graph_conn", "kBET", "iLISI"]
BIO = ["NMI_cluster/label", "ARI_cluster/label", "ASW_label", "isolated_label_F1", "isolated_label_silhouette",
       "cLISI", "cell_cycle_conservation", "trajectory"]


def tsv(path):
    return pd.read_csv(path, sep="\t", comment="#", dtype=str, keep_default_na=False)


def test_build_reproduces_committed_files_and_matches_spec(tmp_path):
    bm.main(str(tmp_path))
    built = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file())
    assert built == ["fits_all.tsv", "manifest_new.tsv", "predictions.csv", "reused.tsv", "tags/R1.tags", "tags/R2.tags",
                     "tags/R3.tags", "tags/T.tags", "tags/T_local.tags", "tags/W1.tags"]
    for f in built:
        assert (tmp_path / f).read_bytes() == (FOLDER / f).read_bytes(), f"{f} differs from the committed file"

    old, new, reused, fits = (tsv(ROOT / "manifests/count_refit.tsv"), tsv(tmp_path / "manifest_new.tsv"),
                              tsv(tmp_path / "reused.tsv"), tsv(tmp_path / "fits_all.tsv"))
    pred = pd.read_csv(tmp_path / "predictions.csv", dtype={"lam": str})
    assert list(new.columns) == list(old.columns)
    assert new.groupby("task").size().to_dict() == dict(atac_large=20, atac_small=20, immune=35, immune_hum_mou=35,
                                                       lung=35, pancreas=35, sim1=30, sim2=30)
    assert set(new.cond) == {"1"} and set(new.seed) == set("01234")
    assert new.tag.str.fullmatch(r"(CR|X1)_[\w.]+_c1_s[0-4]_[0-9a-f]{8}").all()
    # RNA rows: the seed-100 count_refit row at the tuned strength, only the seed (and so the tag) changed
    rna = new[new.experiment == "CR"].drop(columns=["tag", "seed"]).drop_duplicates()
    seed100 = old[old.seed == "100"].drop(columns=["tag", "seed"])
    assert len(rna) == 28 and (rna.merge(seed100, how="left", indicator=True)._merge == "both").all()
    lam = rna.set_index(["task", "arm"]).lam
    assert lam["immune_hum_mou", "barycenter"] == "100" and lam["pancreas", "mmd"] == "100" and lam["lung", "none"] == "0"
    # reused: 4 penalty settings with 5 seeds each, plus conditioned scVI on the four ATAC and simulation tasks
    assert reused.seed.value_counts().to_dict() == dict.fromkeys("01234", 8)
    assert sorted(set(zip(reused.task, reused.arm, reused.lam))) == [
        ("atac_large", "barycenter", "1"), ("atac_large", "discriminator", "0.3"), ("atac_large", "none", "0"),
        ("atac_small", "barycenter", "3"), ("atac_small", "mmd", "10"), ("atac_small", "none", "0"),
        ("sim1", "none", "0"), ("sim2", "none", "0")]
    assert fits.origin.value_counts().to_dict() == dict(new=240, reused=40) and not fits.tag.duplicated().any()
    # predictions: values copied from the tuned-strength tables
    p = pred.set_index(["task", "arm"])
    assert len(p) == 48 and p.kind.value_counts().to_dict() == dict(real=36, sim=12)
    assert p.loc["pancreas", "discriminator"].lam == "3" and p.loc["pancreas", "discriminator"].gain_tuning == pytest.approx(0.0236, abs=5e-5)
    assert p.loc["sim1", "sinkhorn"].lam == "3" and p.loc["sim1", "sinkhorn"].gain_tuning == pytest.approx(0.005780667978748766, abs=1e-15)
    # tag files
    tags = {n: (tmp_path / "tags" / f"{n}.tags").read_text().split() for n in ("R1", "R2", "R3", "W1", "T", "T_local")}
    task_of, seed_of = new.set_index("tag").task, new.set_index("tag").seed
    assert sorted(tags["R1"] + tags["R2"]) == sorted(new[new.experiment == "CR"].tag)
    assert {task_of[t] for t in tags["R3"]} == {"atac_large", "sim2"} and {task_of[t] for t in tags["W1"]} == {"atac_small", "sim1"}
    assert [len(tags[n]) for n in ("R3", "W1", "T", "T_local")] == [50, 50, 11, 4]
    assert {seed_of[t] for t in tags["T"] + tags["T_local"]} == {"0"}
    assert {task_of[t] for t in tags["T_local"]} == {"atac_small"}


TASKS = {"r1": "real", "r2": "real", "s1": "sim"}   # synthetic readout data: 3 arms per task plus "none", seeds 0-2


def make_inputs(tmp, jitter):
    """Write fits, predictions and score files (in two directories, with a decoy for the first-found rule)."""
    rng = np.random.default_rng(7)
    fits, pred, metrics, paths = [], [], {}, {}
    dirs = [tmp / "a", tmp / "b"]
    for d in dirs:
        d.mkdir()
    for ti, task in enumerate(TASKS):
        for ai, arm in enumerate(["none", "x", "y", "z"]):
            base = np.random.default_rng(10 * ti + ai).uniform(0.2, 0.8, len(BATCH + BIO))
            if arm != "none":
                pred.append(dict(task=task, arm=arm, lam=str(3 * ai), kind=TASKS[task], gain_tuning=0.02 * (ai - 2) + 0.01 * ti,
                                 S_tuning=0.5 + 0.05 * ((ai * 5 + ti) % 3) + 0.01 * ai))
            for seed in range(3):
                tag = f"{task}_{arm}_{seed}"
                metrics[tag] = dict(zip(BATCH + BIO, base + jitter * rng.normal(size=len(base))))
                fits.append(dict(tag=tag, task=task, arm=arm, lam="0" if arm == "none" else str(3 * ai), seed=str(seed), origin="new"))
    for seed in range(3):
        metrics[f"r1_x_{seed}"]["trajectory"] = np.nan   # biology metric NaN: skipped
        del metrics[f"r2_y_{seed}"]["cLISI"]             # biology metric absent: skipped
    for i, (tag, m) in enumerate(metrics.items()):
        paths[tag] = dirs[i % 2] / f"{tag}.csv"
        pd.DataFrame([dict(tag=tag, **m)]).to_csv(paths[tag], index=False)
    pd.DataFrame([dict(tag="r1_x_1", **{c: 99.0 for c in BATCH + BIO})]).to_csv(dirs[1] / "r1_x_1.csv", index=False)  # decoy: dir a is first
    pd.DataFrame(fits).to_csv(tmp / "fits.tsv", sep="\t", index=False)
    pd.DataFrame(pred).to_csv(tmp / "pred.csv", index=False)
    return dict(dirs=dirs, paths=paths, metrics=metrics, fits=pd.DataFrame(fits), pred=pd.DataFrame(pred))


def run_readout(tmp, d, *extra):
    ro.main(["--fits", str(tmp / "fits.tsv"), "--scores", *map(str, d["dirs"]), "--predictions", str(tmp / "pred.csv"),
             "--out", str(tmp / "out"), "--boot", "300", *extra])


def selection(m):
    b = np.mean([m[c] for c in BATCH])
    c = np.mean([m[k] for k in BIO if k in m and np.isfinite(m[k])])
    return 0.4 * b + 0.6 * c


@pytest.mark.parametrize("jitter", [0.0, 0.05])
def test_readout_values(tmp_path, jitter):
    d = make_inputs(tmp_path, jitter)
    missing = "r2_z_2"
    d["paths"][missing].unlink()
    (tmp_path / "allow.txt").write_text(missing + "\n")
    run_readout(tmp_path, d, "--allow-missing", str(tmp_path / "allow.txt"))

    S = {t: selection(m) for t, m in d["metrics"].items() if t != missing}

    def got_tags(task, arm):
        return [t for t in S if t.startswith(f"{task}_{arm}_")]

    cells = pd.read_csv(tmp_path / "out/readout_cells.csv", dtype={"lam": str})
    assert list(cells.columns) == ["task", "arm", "lam", "kind", "n_seeds", "S_new_mean", "S_plain_new_mean", "gain_tuning",
                                   "gain_new", "shrinkage", "above_scvi_new"]
    assert len(cells) == 9 and cells.n_seeds.tolist() == [3, 3, 3, 3, 3, 2, 3, 3, 3]
    for r in cells.itertuples():
        mean, plain = np.mean([S[t] for t in got_tags(r.task, r.arm)]), np.mean([S[t] for t in got_tags(r.task, "none")])
        pr = d["pred"][(d["pred"].task == r.task) & (d["pred"].arm == r.arm)].iloc[0]
        assert (r.lam, r.kind, r.gain_tuning) == (pr.lam, pr.kind, pytest.approx(pr.gain_tuning))
        assert (r.S_new_mean, r.S_plain_new_mean, r.gain_new, r.shrinkage) == pytest.approx(
            (mean, plain, mean - plain, mean - plain - pr.gain_tuning), abs=1e-12)
        assert r.above_scvi_new == (mean - plain > 0)
    real, sim = cells[cells.kind == "real"], cells[cells.kind == "sim"]
    s = json.loads((tmp_path / "out/readout_summary.json").read_text())
    assert s["primary_mean_shrinkage"] == pytest.approx(real.shrinkage.mean(), abs=1e-12)
    assert s["sim_mean_shrinkage"] == pytest.approx(sim.shrinkage.mean(), abs=1e-12)
    assert (s["n_real_cells"], s["n_real_above_scvi_new"], s["n_real_above_scvi_tuning"]) == (
        6, int((real.gain_new > 0).sum()), int((real.gain_tuning > 0).sum()))
    for task, g in d["pred"].groupby("task"):
        c = cells[cells.task == task]
        assert s["tau_b_by_task"][task] == pytest.approx(kendalltau(g.S_tuning, c.S_new_mean, variant="b")[0], abs=1e-12)
    assert (s["boot"], s["seed"]) == (300, 0)
    lo, hi = s["ci95"]
    if jitter == 0:   # identical seeds: every resample has the same means, so the interval is the point estimate
        assert (lo, hi) == pytest.approx((s["primary_mean_shrinkage"],) * 2, abs=1e-12)
    else:
        assert lo < s["primary_mean_shrinkage"] < hi
    sha = s["sha256"]
    assert len(sha) == 3 + 35 and str(tmp_path / "b/r1_x_1.csv") not in sha     # fits, predictions, allow file + 35 score files
    assert sha[str(tmp_path / "fits.tsv")] == hashlib.sha256((tmp_path / "fits.tsv").read_bytes()).hexdigest()
    first = (tmp_path / "out/readout_summary.json").read_bytes()
    run_readout(tmp_path, d, "--allow-missing", str(tmp_path / "allow.txt"))
    assert (tmp_path / "out/readout_summary.json").read_bytes() == first


@pytest.mark.parametrize("defect", ["missing", "nan_batch", "absent_batch", "no_biology"])
def test_readout_stops_naming_the_tag(tmp_path, defect):
    d = make_inputs(tmp_path, 0.05)
    tag = "r2_x_1"
    path, m = d["paths"][tag], dict(d["metrics"][tag])
    if defect == "missing":
        path.unlink()
    else:
        if defect == "nan_batch":
            m["kBET"] = np.nan
        if defect == "absent_batch":
            del m["iLISI"]
        if defect == "no_biology":
            m.update(dict.fromkeys(BIO, np.nan))
        pd.DataFrame([m]).to_csv(path, index=False)
    with pytest.raises(SystemExit, match=tag):
        run_readout(tmp_path, d)


def test_latent_check_counts_distinct_rows_and_names_missing_tags(tmp_path):
    rng = np.random.default_rng(0)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    np.savez(a / "spread.npz", z=rng.normal(size=(300, 4)))
    np.savez(a / "collapsed.npz", z=np.tile(rng.normal(size=(1, 4)), (200, 1)))
    np.savez(b / "boundary.npz", z=np.repeat(rng.normal(size=(2, 4)), 100, axis=0))   # 2 distinct of 200 = exactly 1%: not degenerate
    np.savez(b / "nokey.npz", y=np.zeros((5, 2)))
    fits = tmp_path / "fits.tsv"

    def run(*tags):
        pd.DataFrame(dict(tag=tags, task="t")).to_csv(fits, sep="\t", index=False)
        lc.main(["--fits", str(fits), "--latents", str(a), str(b), "--out", str(tmp_path / "out.csv")])

    run("spread", "collapsed", "boundary")
    out = pd.read_csv(tmp_path / "out.csv")
    assert out.to_dict("list") == dict(tag=["spread", "collapsed", "boundary"], n_cells=[300, 200, 200],
                                       n_distinct=[300, 1, 2], degenerate=[False, True, False])
    for tag in ("absent", "nokey"):
        with pytest.raises(SystemExit, match=tag):
            run("spread", tag)
