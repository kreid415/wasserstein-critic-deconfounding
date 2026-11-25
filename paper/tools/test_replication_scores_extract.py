"""Tests of the replication score extract, including malformed score files and run lists."""
import csv
import hashlib
import io
from pathlib import Path
import subprocess

import pandas as pd
import pytest

import replication_scores_extract as ex


def test_original_scores_reproduce(tmp_path, monkeypatch):
    if subprocess.run(["git", "-C", str(ex.REPO), "cat-file", "-e", ex.REV], capture_output=True).returncode:
        pytest.skip(f"missing commit {ex.REV}")
    index = ex.validity()
    if not all(Path(p).is_file() for p in index.score_file):
        pytest.skip("original replication score files unavailable")
    expected = ex.OUT.read_bytes()
    monkeypatch.setattr(ex, "OUT", tmp_path / ex.OUT.name)
    assert ex.main(["--check"]) == 1
    assert ex.main([]) == 0 and ex.OUT.read_bytes() == expected
    assert ex.main(["--check"]) == 0
    rows = pd.read_csv(ex.OUT, dtype=str, keep_default_na=False)
    assert list(rows.columns) == ex.COLUMNS
    assert rows.tag.is_monotonic_increasing and rows.tag.is_unique and len(rows) == 895
    sources = index.set_index("tag")
    for row in rows.to_dict("records"):
        data = Path(sources.at[row["tag"], "score_file"]).read_bytes()
        source, = csv.DictReader(io.StringIO(data.decode()))
        assert row.pop("score_sha256") == hashlib.sha256(data).hexdigest()
        assert row == {k: source[k] for k in row}
    ex.OUT.write_bytes(expected + b"\n")
    assert ex.main(["--check"]) == 1


@pytest.mark.parametrize("fault,message", [
    ("invalid", "invalid score"), ("count", "expected 1 rows"), ("duplicate", "duplicate tag"),
    ("run_tag", "differ from run list"), ("file_tag", "expected tag"), ("empty", "one score row"),
    ("extra", "one score row"), ("index_seed", "inconsistent seed"), ("strength", "fit differs"),
    ("checksum", "checksum mismatch"),
])
def test_extract_rejects_bad_inputs(fault, message, tmp_path, monkeypatch):  # test-reason: each corruption must fail before the extract is written
    path = tmp_path / "score.csv"
    row = dict(tag="x", experiment="X1", task="lung", arm="mmd", lam=3, cond=1, seed=0)
    runs = pd.DataFrame([row])
    index = pd.DataFrame([dict(tag="x", task="lung", arm="mmd", seed="0", valid="True", score_file=str(path))])
    expected = 1
    if fault == "invalid":
        index.loc[0, "valid"] = "False"
    elif fault == "count":
        runs = runs.iloc[:0]
    elif fault == "duplicate":
        index, runs = pd.concat([index, index]), pd.concat([runs, runs])
        expected = 2
    elif fault == "run_tag":
        runs.loc[0, "tag"] = "another"
    elif fault == "file_tag":
        row["tag"] = "another"
    elif fault == "index_seed":
        index.loc[0, "seed"] = "1"
    elif fault == "strength":
        runs.loc[0, "lam"] = 1
    records = [] if fault == "empty" else [row] * (2 if fault == "extra" else 1)
    pd.DataFrame(records, columns=row).to_csv(path, index=False)
    with pytest.raises(AssertionError, match=message):
        if fault == "checksum":
            monkeypatch.setattr(ex, "show", lambda p, rev: b"bad  score.csv\n" if p.endswith(".sha256") else path.read_bytes())
            ex.git_file("test", path.name)
        else:
            ex.extract(index, runs, expected)
