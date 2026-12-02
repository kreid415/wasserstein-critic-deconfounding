"""The minimax JS discriminator arm (`discriminator_minimax`): training plan, fitter guards, manifest builder, launch
entries and the bit-identity script's base export. Run in the scvi env:
    WCD_SRC=src python -m pytest -q tests/scvi/test_minimax_arm.py
"""
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scvi")
import anndata as ad  # noqa: E402
import torch.nn.functional as F  # noqa: E402, N812

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("WCD_SRC", os.path.join(ROOT, "src"))
import scvi_adversarial_plan as plan  # noqa: E402
import fit_paper_config as fpc  # noqa: E402
import check_arm_bitidentity as bi  # noqa: E402
import build_minimax_manifest as bld  # noqa: E402
import build_count_refit_manifest as crm  # noqa: E402

ARM = "discriminator_minimax"
BASE = "1dc1e93"
MANIFEST = os.path.join(ROOT, "manifests", "count_refit_minimax.tsv")
OUTPUTS = ["manifests/count_refit_minimax.tsv", "experiments/minimax_arm/job_split.csv",
           *[f"cluster/jhpce/tags/minimax_{j}.tags" for j in ("mm1", "mm2", "mmL", "test_mmT")]]


def _toy(n=600, g=60, k=3, seed=0):
    rng = np.random.default_rng(seed)
    b, ct = rng.integers(0, k, n), rng.integers(0, 3, n)
    mu = np.exp(rng.normal(0, 1, (3, g)))[ct] * np.exp(rng.normal(0, 0.5, (k, g)))[b]
    X = rng.poisson(mu).astype(np.float32)
    a = ad.AnnData(X)
    a.layers["counts"] = X.copy()
    a.obs["batch"] = pd.Categorical([f"b{i}" for i in b])
    a.obs["celltype"] = [f"t{i}" for i in ct]
    return a


def _fit(arm, conditioned, **over):
    kw = dict(adversary=arm, d_coef=1.0, n_critic=None, reference_batch=None, adv_input="mean", zstd=False,
              n_latent=4, max_epochs=1, batch_size=128, seed=0, conditioned=conditioned)
    kw.update(over)
    return plan.fit_adversarial_scvi(_toy(), "batch", **kw)


def _tags(path):
    with open(os.path.join(ROOT, path)) as f:
        return [t.strip() for t in f if t.strip() and not t.startswith("#")]


@pytest.mark.parametrize("conditioned", [True, False])
def test_encoder_term_is_negative_cross_entropy(conditioned, monkeypatch):
    """The arm is `discriminator` with only the encoder term replaced: patching the fool loss of `discriminator` to
    -CE(true batch) gives the same latent bit for bit, and the stock fool loss gives another one."""
    z_min, model = _fit(ARM, conditioned)
    assert np.isfinite(z_min).all() and any(k.startswith("adv_acc") for k in model.history_)
    assert not np.array_equal(z_min, _fit("discriminator", conditioned)[0])
    monkeypatch.setattr(plan.WassersteinAdversarialTrainingPlan, "_fool_loss",
                        lambda self, z, b: -F.cross_entropy(self._wcd_head(z, None), b))
    assert np.array_equal(z_min, _fit("discriminator", conditioned)[0])


@pytest.mark.parametrize("over,msg", [
    (dict(n_critic=5), "exactly one"), (dict(r1_gamma=10.0), "r1_gamma"),
    (dict(iw_weights={f"b{i}": {f"t{j}": 1.0 for j in range(3)} for i in range(3)}), "importance weights are defined"),
    (dict(adversary=ARM + "_sn"), "_sn is only valid"),
    (dict(adversary=ARM + "_r1", r1_gamma=10.0), "_r1 is only valid")])
# test-reason: the arm must be refused wherever n_critic, r1_gamma, importance weights, _sn or _r1 are given (registration in the right tuples)
def test_minimax_refusals(over, msg):
    with pytest.raises(ValueError, match=msg):
        _fit(ARM, True, **over)


def test_fitter_refuses_what_the_arm_does_not_define(tmp_path, monkeypatch):
    for key in ("adv_width", "adv_lr"):
        with pytest.raises(ValueError, match="do not apply"):
            fpc.check_extra("t", ARM, {key: 64})
    fpc.check_extra("t", ARM, {})
    row = pd.read_csv(MANIFEST, sep="\t", comment="#", dtype=str, keep_default_na=False).iloc[0]
    man = tmp_path / "m.tsv"
    pd.DataFrame([{**row, "lam": "0"}]).to_csv(man, sep="\t", index=False)
    for k, v in dict(MANIFEST=str(man), TAG=row.tag, OUT_DIR=str(tmp_path), PREPPED_DIR=str(tmp_path)).items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError, match="adversarial arm with lam=0"):
        fpc.main()


def test_manifest_builder(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["build_minimax_manifest.py", "--out-dir", str(tmp_path)])
    bld.main()
    for f in OUTPUTS:      # the generated files kept in the tree are exactly what the builder writes
        assert (tmp_path / f).read_bytes() == open(os.path.join(ROOT, f), "rb").read(), f
    src = crm.read(os.path.join(ROOT, "manifests", "count_refit.tsv"))
    src = src[src.arm == "discriminator"].reset_index(drop=True)
    new = crm.read(MANIFEST)
    assert open(MANIFEST).readline().startswith("#") and "scripts/build_minimax_manifest.py" in open(MANIFEST).readline()
    assert len(new) == 285 and list(new.columns) == list(src.columns) and new.tag.is_unique
    assert (new.arm == ARM).all() and new.drop(columns=["tag", "arm"]).equals(src.drop(columns=["tag", "arm"]))
    assert new.tag.tolist() == [crm.tag(r) for _, r in new.iterrows()]
    jobs = {j: _tags(f"cluster/jhpce/tags/minimax_{j}.tags") for j in ("mm1", "mm2", "mmL")}
    assert sorted(sum(jobs.values(), [])) == sorted(new.tag)
    by = new.set_index("tag")
    assert set(by.loc[jobs["mmL"]].task) == {"atac_large_peaks"} and len(jobs["mmL"]) == 9
    mins = pd.read_csv(os.path.join(ROOT, "experiments", "count_refit", "fit_minutes.csv"), index_col=0).loc["discriminator"]
    lane_h = {j: sum(mins[t] for t in by.loc[tags].task) / 60 for j, tags in jobs.items()}
    assert abs(lane_h["mm1"] - lane_h["mm2"]) < 4          # greedy blocks of <= 9 lane hours
    for j in ("mm1", "mm2"):      # a (task, cond) block is never split between the two jobs
        assert not set(zip(by.loc[jobs[j]].task, by.loc[jobs[j]].cond)) & set(
            zip(by.loc[jobs["mm1" if j == "mm2" else "mm2"]].task, by.loc[jobs["mm1" if j == "mm2" else "mm2"]].cond))
    t = by.loc[_tags("cluster/jhpce/tags/minimax_test_mmT.tags")]
    assert len(t) == 4 and set(t.task) == {"pancreas"} and set(t.seed) == {"100"}
    for c, d in t.groupby("cond"):
        lam = by[(by.task == "pancreas") & (by.seed == "100") & (by.cond == c)].lam.astype(float)
        assert sorted(d.lam.astype(float)) == [lam.min(), lam.max()]
    split = pd.read_csv(os.path.join(ROOT, "experiments", "minimax_arm", "job_split.csv"))
    assert split.job.tolist() == ["mm1", "mm2", "mmL"] and split.lanes.tolist() == [8, 8, 3]
    assert split.lane_hours.tolist() == [round(lane_h[j], 2) for j in split.job]
    assert split.gpu_hours.tolist() == [round(h / n, 2) for h, n in zip(split.lane_hours, split.lanes)]


def test_builder_refusals(monkeypatch):
    src = crm.read(os.path.join(ROOT, "manifests", "count_refit.tsv"))
    with pytest.raises(ValueError, match="expected 285"):
        bld.build_rows(src.drop(src.index[src.arm == "discriminator"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        monkeypatch.setattr(crm, "tag", lambda r: "same")
        bld.build_rows(src)
    with pytest.raises(ValueError, match="collide"):
        monkeypatch.setattr(crm, "tag", lambda r: r["tag"])
        bld.build_rows(src)
    rows = crm.read(MANIFEST)
    minutes = pd.read_csv(os.path.join(ROOT, "experiments", "count_refit", "fit_minutes.csv"), index_col=0)
    with pytest.raises(ValueError, match="no measured"):
        bld.split_jobs(rows, minutes.drop(columns="lung"))
    with pytest.raises(ValueError, match="4 rows"):
        bld.split_jobs(rows[~((rows.task == "pancreas") & (rows.cond == "0"))], minutes)


# test-reason: the prod_command JOBS entries (tasks, experiments, tags, manifest) match the generated tags files
def test_launch_entries():
    spec = importlib.util.spec_from_file_location("prod_command", os.path.join(ROOT, "cluster", "jhpce", "prod_command.py"))
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    by = crm.read(MANIFEST).set_index("tag")
    for job, tags_file, stage in [("mmT", "minimax_test_mmT", "minimax_arm_test"), ("mm1", "minimax_mm1", "minimax_arm"),
                                  ("mm2", "minimax_mm2", "minimax_arm"), ("mmL", "minimax_mmL", "minimax_arm")]:
        j, d = pc.JOBS[job], by.loc[_tags(f"cluster/jhpce/tags/{tags_file}.tags")]
        assert (j["stage"], j["tags"], j["manifest"]) == (stage, f"cluster/jhpce/tags/{tags_file}.tags",
                                                         "manifests/count_refit_minimax.tsv")
        assert j["tasks"] == " ".join(sorted(d.task.unique())) and j["experiments"] == " ".join(sorted(d.experiment.unique()))


def test_export_base_copies_fit_outcome(tmp_path):
    """The base plan imports scripts/fit_outcome.py (since b0564fb): export_base must copy it, or the base copy fails."""
    bi.export_base(BASE, str(tmp_path))
    subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import scvi_adversarial_plan",
                    str(tmp_path / "scripts")], check=True)
