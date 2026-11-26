"""Value checks for count-only refit score QC."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "experiments/count_refit_qc/qc_scores.py"
SPEC = importlib.util.spec_from_file_location("qc_scores", SCRIPT)
qc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qc)


def test_composites_keep_batch_nan_and_ignore_biology_nan():  # test-reason: required distinct NaN rules for batch and biology composites
    frame = pd.DataFrame({"a": [1.0, np.nan, np.nan], "b": [0.5, 0.5, np.nan]})
    qc.composite(frame, ["a", "b"], "batch", False)
    qc.composite(frame, ["a", "b"], "bio", True)
    assert frame.batch.iloc[0] == pytest.approx(.75)
    assert np.isnan(frame.batch.iloc[1:]).all()
    assert frame.bio.iloc[1] == pytest.approx(.5)
    assert np.isnan(frame.bio.iloc[2])


def test_biology_metric_counts_use_metrics_finite_in_every_task_row():  # test-reason: catches per-task completeness counts used in the lung report sentence
    _, metrics = qc.metric_lists(SCRIPT.parents[2])
    refit = pd.DataFrame([{"task": "lung", **{metric: .5 for metric in metrics}}
                          for _ in range(2)])
    original = pd.DataFrame([{"task": "lung", **{metric: .5 for metric in metrics}}
                             for _ in range(2)])
    refit[["isolated_label_F1", "isolated_label_silhouette", "trajectory"]] = np.nan
    original["trajectory"] = np.nan
    assert qc.biology_metric_counts(refit, original, metrics) == {"lung": (5, 7)}


def test_seed_outlier_threshold_flags_only_value_above_point_one():  # test-reason: checks fixed 0.10 cutoff on both sides for batch and biology composites
    rows = []
    for lam, values in ((0.0, [0, 0, 0]), (1.0, [0, 0, .099]), (2.0, [0, 0, .101])):
        for seed, value in enumerate(values):
            rows.append({"tag": f"t{lam}-{seed}", "experiment": "CR", "task": "t", "arm": "a",
                         "lam": lam, "cond": 1, "seed": seed, "n_latent": 10,
                         "batch": value, "bio": value, "original_batch": 0., "original_bio": 0.,
                         "d_batch": value, "d_bio": value})
    flags = qc.flag_rows(pd.DataFrame(rows), [], [])
    got = flags[flags.check == "seed_outlier"]
    assert set(got.tag) == {"t2.0-2"}
    assert set(got.metric) == {"batch", "bio"}
    assert np.allclose(got.threshold, .10)


def test_seed_outlier_scale_uses_within_config_deviations():  # test-reason: regression, scale must use within-config deviations
    rows = []
    for lam, values in ((0.0, [.2, .2, .35]), (1.0, [.8, .8, .8])):
        for seed, value in enumerate(values):
            rows.append({"tag": f"config{lam}-seed{seed}", "experiment": "CR", "task": "t", "arm": "a",
                         "lam": lam, "cond": 1, "seed": seed, "n_latent": 10,
                         "batch": value, "bio": value, "original_batch": .5, "original_bio": .5,
                         "d_batch": value - .5, "d_bio": value - .5})
    flags = qc.flag_rows(pd.DataFrame(rows), [], [])
    outliers = flags[flags.check == "seed_outlier"]
    assert set(outliers.tag) == {"config0.0-seed2"}
    assert set(outliers.metric) == {"batch", "bio"}
    assert np.allclose(outliers.deviation, .15)
    assert np.allclose(outliers.threshold, .10)


def test_pair_key_includes_n_latent_to_separate_duplicate_candidates():  # test-reason: catches CPU-tool collisions if n_latent is dropped from the pairing key
    refit = pd.DataFrame([
        {"tag": "r10", "experiment": "CR", "task": "task", "arm": "tool", "lam": 0., "cond": 0, "seed": 0, "n_latent": 10, "batch": .2, "bio": .5},
        {"tag": "r20", "experiment": "CR", "task": "task", "arm": "tool", "lam": 0., "cond": 0, "seed": 0, "n_latent": 20, "batch": .3, "bio": .6},
    ])
    original = pd.DataFrame([
        {"tag": "o10", "task": "task", "arm": "tool", "lam": 0., "cond": 0, "seed": 0, "n_latent": 10, "a": .2, "b": .5},
        {"tag": "o20", "task": "task", "arm": "tool", "lam": 0., "cond": 0, "seed": 0, "n_latent": 20, "a": .3, "b": .6},
    ])
    paired = qc.pair_original(refit, original, ["a"], ["b"])
    assert paired.original_tag.tolist() == ["o10", "o20"]
    assert paired.d_batch.tolist() == pytest.approx([0, 0])


def test_pairing_errors_for_unmatched_original_key():
    refit = pd.DataFrame([{"tag": "r", "experiment": "CR", "task": "missing", "arm": "a", "lam": 0., "cond": 1, "seed": 1, "n_latent": 10, "batch": .2, "bio": .5}])
    original = pd.DataFrame([{"tag": "o", "task": "other", "arm": "a", "lam": 0., "cond": 1, "seed": 1, "n_latent": 10, "a": .1, "b": .2}])
    with pytest.raises(ValueError, match="unmatched original rows: 1"):
        qc.pair_original(refit, original, ["a"], ["b"])


def _valid_input_dir(path):
    (path / "scores").mkdir(parents=True)
    design = {"tag": "t", "experiment": "CR", "task": "task", "counts": "valid", "arm": "a", "lam": 0.,
              "n_critic": 0, "adv_input": "mean", "zstd": 0, "cond": 1, "decoder": "SCVI", "n_latent": 10,
              "n_layers": 1, "n_hidden": 8, "likelihood": "zinb", "batch_size": 4, "max_epochs": 2,
              "train_size": .9, "seed": 0, "reference": "auto", "extra": "{}"}
    cpu_design = dict(design, tag="u", seed=1)
    batch, bio = qc.metric_lists(SCRIPT.parents[2])
    score = {"tag": "t", "experiment": "CR", "task": "task", "arm": "a", "lam": 0., "cond": 1, "seed": 0, "n_latent": 10}
    score.update({metric: .5 for metric in batch + bio})
    cpu_score = dict(score, tag="u", seed=1)
    pd.DataFrame([design]).to_csv(path / "manifest_gpu.tsv", sep="\t", index=False)
    pd.DataFrame([cpu_design]).to_csv(path / "manifest_cpu.tsv", sep="\t", index=False)
    pd.DataFrame([score]).to_csv(path / "scores" / "t.csv", index=False)
    pd.DataFrame([cpu_score]).to_csv(path / "scores" / "u.csv", index=False)
    return design, score


@pytest.mark.parametrize("case, message", [
    ("duplicate_manifest", "manifest contains duplicate tags"),
    ("row_count", "expected one score row"),
    ("filename", "score tag does not equal file name"),
    ("duplicate_scores", "score files contain duplicate tags"),
    ("tag_set", "score tags differ from manifest"),
    ("identity", "score arm differs from manifest"),
    ("missing_metric", "score files are missing metric"),
])
def test_input_validation_rejects_invalid_rows(case, message, tmp_path, monkeypatch):  # test-reason: covers distinct fail-fast input errors
    design, score = _valid_input_dir(tmp_path)
    score_path = tmp_path / "scores" / "t.csv"
    if case == "duplicate_manifest":
        pd.DataFrame([design, design]).to_csv(tmp_path / "manifest_gpu.tsv", sep="\t", index=False)
    elif case == "row_count":
        pd.DataFrame([score, score]).to_csv(score_path, index=False)
    elif case == "filename":
        score["tag"] = "wrong"
        pd.DataFrame([score]).to_csv(score_path, index=False)
    elif case == "duplicate_scores":
        original_glob = Path.glob
        monkeypatch.setattr(Path, "glob", lambda self, pattern: list(original_glob(self, pattern)) * 2
                            if self == tmp_path / "scores" else original_glob(self, pattern))
    elif case == "tag_set":
        design["tag"] = "manifest_only"
        pd.DataFrame([design]).to_csv(tmp_path / "manifest_gpu.tsv", sep="\t", index=False)
    elif case == "identity":
        score["arm"] = "wrong"
        pd.DataFrame([score]).to_csv(score_path, index=False)
    else:
        score.pop("kBET")
        pd.DataFrame([score]).to_csv(score_path, index=False)
        cpu_score = pd.read_csv(tmp_path / "scores" / "u.csv").drop(columns="kBET")
        cpu_score.to_csv(tmp_path / "scores" / "u.csv", index=False)
    batch, bio = qc.metric_lists(SCRIPT.parents[2])
    with pytest.raises(ValueError, match=message):
        qc.read_inputs(tmp_path, batch, bio)


def test_metric_flags_detect_range_nan_pattern_and_large_shift():  # test-reason: covers value and missingness flag branches
    row = {"tag": "x", "experiment": "CR", "task": "t", "arm": "a", "lam": 0., "cond": 1, "seed": 0,
           "n_latent": 10, "score": 1.2, "original_score": np.nan, "batch": .4, "bio": .4,
           "original_batch": .1, "original_bio": .1, "d_batch": .3, "d_bio": .3}
    flags = qc.flag_rows(pd.DataFrame([row]), ["score"], [])
    assert set(flags.check) == {"out_of_range", "nan_pattern", "large_shift"}


def test_plot_has_task_columns_and_handles_all_missing_deltas(tmp_path):  # test-reason: exercises empty-value panel and later task-column plotting
    paired = pd.DataFrame([{"task": "one", "arm": "a", "d_batch": .1, "d_bio": .2},
                           {"task": "two", "arm": "b", "d_batch": np.nan, "d_bio": .3}])
    qc.plot_summary(paired, tmp_path)
    assert (tmp_path / "qc_paired_delta.png").is_file()
    assert (tmp_path / "qc_paired_delta.pdf").is_file()


def test_pipeline_writes_qc_outputs_from_synthetic_inputs(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    (inputs / "scores").mkdir(parents=True)
    out = tmp_path / "results"
    manifest = []
    batch, bio = qc.metric_lists(SCRIPT.parents[2])
    for seed in range(3):
        tag = f"CR_t_a_l0_c1_s{seed}"
        design = {"tag": tag, "experiment": "CR", "task": "t", "counts": "valid", "arm": "a", "lam": 0.,
                  "n_critic": 0, "adv_input": "mean", "zstd": 0, "cond": 1, "decoder": "SCVI", "n_latent": 10,
                  "n_layers": 1, "n_hidden": 8, "likelihood": "zinb", "batch_size": 4, "max_epochs": 2,
                  "train_size": .9, "seed": seed, "reference": "auto", "extra": "{}"}
        manifest.append(design)
        score = {"tag": tag, "experiment": "CR", "task": "t", "arm": "a", "lam": 0., "cond": 1, "seed": seed, "n_latent": 10,
                 "kbet_labels_skipped": seed, "kbet_labels_forced_one": 0, "traj_root_fallback": seed == 1}
        score.update({m: .5 + seed * .01 for m in batch + bio})
        pd.DataFrame([score]).to_csv(inputs / "scores" / f"{tag}.csv", index=False)
    pd.DataFrame(manifest[:2]).to_csv(inputs / "manifest_gpu.tsv", sep="\t", index=False)
    pd.DataFrame(manifest[2:]).to_csv(inputs / "manifest_cpu.tsv", sep="\t", index=False)
    original = []
    for seed in range(3):
        row = {"tag": f"o{seed}", "experiment": "A1", "task": "t", "arm": "a", "lam": 0., "cond": 1, "seed": seed, "n_latent": 10}
        row.update({m: .4 + seed * .01 for m in batch + bio})
        original.append(row)
    pd.DataFrame(original).to_csv(inputs / "metric_scores.csv", index=False)
    monkeypatch.setattr("sys.argv", ["qc_scores.py", "--inputs", str(inputs), "--out", str(out)])
    qc.main()
    assert len(pd.read_csv(out / "qc_merged.csv")) == 3
    assert len(pd.read_csv(out / "qc_paired_summary.csv")) == 1
    assert {"qc_flags.csv", "qc_paired_delta.png", "qc_paired_delta.pdf", "QC_REPORT.md", "MANIFEST.sha256"} <= {p.name for p in out.iterdir()}

