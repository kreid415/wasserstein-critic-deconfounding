"""Test of reference_batch_coverage.py on tiny made-up latent files (run from the repository root:
python -m pytest paper/tools/test_reference_batch_coverage.py)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reference_batch_coverage as rbc  # noqa: E402

# batch A: types x x y y (entropy ln 2, tied with the smaller batch C: x y), batch B: eight x and one z (lower entropy, the only batch with z)
BATCH = np.array(list("AAAA" + "BBBBBBBBB" + "CC"))
CELLTYPE = np.array(list("xxyy" + "xxxxxxxxz" + "xy"))


def make_run(tmp_path, reference="A", extra_row=False):
    (tmp_path / "inputs").mkdir(parents=True)
    (tmp_path / "latents").mkdir()
    lat, man = [], ["# made-up run", "tag\texperiment\ttask\tarm\tcond\tseed"]
    for t in rbc.TASKS:
        tag = f"A1_{t}_none_l0_c1_s100"
        path = tmp_path / "latents" / f"{tag}.npz"
        np.savez(path, batch=BATCH, celltype=CELLTYPE, config=np.array(json.dumps(dict(reference_name=reference))))
        lat.append(f"{tag}\t{path}")
        man += [f"{tag}\tA1\t{t}\tnone\t1\t100", f"A1_{t}_none_l0_c0_s100\tA1\t{t}\tnone\t0\t100", f"A1_{t}_mmd_l1_c1_s100\tA1\t{t}\tmmd\t1\t100"]
    if extra_row:
        man.append(f"A1_lung_none_again\tA1\tlung\tnone\t1\t100")
        lat.append(f"A1_lung_none_again\t{tmp_path / 'latents' / 'A1_lung_none_l0_c1_s100.npz'}")
    (tmp_path / "inputs/latents.tsv").write_text("\n".join(lat) + "\n")
    (tmp_path / "inputs/manifest.tsv").write_text("\n".join(man) + "\n")
    return tmp_path


def test_coverage_of_the_reference_batch_and_the_run_record(tmp_path):  # test-reason: known-answer check of the reference by cell-type entropy (the tie with a smaller batch goes to the larger), the counts and the missing types, the record of the run folder and latents.tsv hash, and the loud failures for a reference that is not the highest-entropy batch or a task without exactly one conditioned-scVI latent
    run = make_run(tmp_path / "run")
    out = tmp_path / "out"
    cov = rbc.main(run, out)
    assert list(cov.columns) == ["task", "n_cells", "n_batches", "n_types", "reference", "ref_types", "missing_types"] and list(cov.task) == rbc.TASKS
    r = cov.iloc[0]
    assert (r.n_cells, r.n_batches, r.n_types, r.reference, r.ref_types, r.missing_types) == (15, 3, 3, "A", 2, "z")
    assert pd.read_csv(out / "reference_batch_coverage.csv").missing_types.eq("z").all()
    rec = json.loads((out / "reference_batch_coverage.json").read_text())
    assert rec == dict(run_folder=str(run), latents_tsv_sha256=hashlib.sha256((run / "inputs/latents.tsv").read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="highest cell-type entropy"):
        rbc.main(make_run(tmp_path / "wrong_reference", reference="B"), tmp_path / "out2")
    with pytest.raises(ValueError, match="expected one conditioned-scVI seed-100 latent"):
        rbc.main(make_run(tmp_path / "two_latents", extra_row=True), tmp_path / "out3")


def test_the_committed_table_has_the_eight_tasks_and_a_run_record():  # test-reason: the committed csv and its record must come from one run of the script over the eight tasks; catches a hand edit or a table of the six tasks
    fd = HERE.parent / "figure_data"
    cov = pd.read_csv(fd / "reference_batch_coverage.csv", keep_default_na=False)
    assert list(cov.task) == rbc.TASKS and (cov.ref_types <= cov.n_types).all()
    assert (cov.missing_types.str.count(";").add(1).where(cov.missing_types != "", 0) == cov.n_types - cov.ref_types).all()
    assert len(json.loads((fd / "reference_batch_coverage.json").read_text())["latents_tsv_sha256"]) == 64
