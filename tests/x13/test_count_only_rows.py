"""Count-only CPU row selection and input provenance checks using toy data."""
import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import build_paper_manifest as bpm  # noqa: E402
import run_cpu_baselines as rcb  # noqa: E402


@pytest.mark.parametrize("counts,accepted", [("valid", True), ("scib", True), ("raw", False), ("VALID", False)])
def test_prepped_path(counts, accepted, tmp_path):
    if accepted:
        assert rcb.prepped_path(tmp_path, "toy", counts) == os.path.join(tmp_path, f"toy__{counts}.h5ad")
    else:
        with pytest.raises(ValueError):
            rcb.prepped_path(tmp_path, "toy", counts)


def _row(experiment="CR", counts="valid"):
    row = bpm.cpu_row("toy", "pca", None, 0, 2)
    row.update(tag=f"{experiment}_{counts}_toy_pca", experiment=experiment, counts=counts)
    return row


def _write_manifest(path, rows):
    pd.DataFrame(rows)[bpm.COLS].to_csv(path, sep="\t", index=False)
    return path


def test_select_rows_accepts_count_only_and_refuses_invalid_counts_or_experiment(tmp_path):
    row = _row()
    path = _write_manifest(tmp_path / "m.tsv", [row])
    selected = rcb.select_rows(path)
    assert selected.tag.tolist() == [row["tag"]]

    bad_counts = _row(counts="raw")
    bad_counts_path = _write_manifest(tmp_path / "bad_counts.tsv", [bad_counts])
    with pytest.raises(ValueError, match="counts"):
        rcb.select_rows(bad_counts_path)

    other_experiment = _row(experiment="A1")
    other_path = _write_manifest(tmp_path / "other.tsv", [other_experiment])
    with pytest.raises(ValueError, match="not X13 or CR CPU rows"):
        rcb.select_rows(other_path, tags=[other_experiment["tag"]])
    with pytest.raises(ValueError, match="no X13 or CR CPU rows selected"):
        rcb.select_rows(other_path)


def test_main_records_count_only_prepped_file(tmp_path, monkeypatch):
    a = ad.AnnData(sp.csr_matrix(np.ones((4, 3), dtype=np.float32)))
    a.obs_names = [f"cell{i}" for i in range(a.n_obs)]
    a.var_names = [f"g{i}" for i in range(a.n_vars)]
    a.obs["batch"] = ["b0", "b0", "b1", "b1"]
    a.obs["celltype"] = ["t0", "t1", "t0", "t1"]
    a.var["highly_variable"] = [True, False, True]
    a.write_h5ad(tmp_path / "toy__valid.h5ad")
    row = _row()
    manifest = _write_manifest(tmp_path / "m.tsv", [row])

    monkeypatch.setattr(rcb, "embed", lambda x, arm, dims, value, threads=1: (np.ones((x.n_obs, dims)), {}))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["run_cpu_baselines.py", "--manifest", str(manifest), "--prepped-dir",
                                      str(tmp_path), "--out-dir", str(out)])
    rcb.main()

    data = np.load(out / "latents" / f"{row['tag']}.npz", allow_pickle=False)
    config = json.loads(str(data["config"]))
    assert config["prepped_file"] == "toy__valid.h5ad"
