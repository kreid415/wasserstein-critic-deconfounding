"""Extract the X1 replication metrics from the score files listed at commit a475ea3.

Inputs are score_validity.csv in the agreement result, its checksum manifest, the X1
run list, and the original single-row score files. Preserve metric text and empty cells.
Output is paper/figure_data/replication_metric_scores.csv, sorted by tag.
Run from the repository root: python paper/tools/replication_scores_extract.py [--check]
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import subprocess

import pandas as pd

from rescaled_score_check import BATCH, BIO

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "paper/figure_data/replication_metric_scores.csv"
REV = "a475ea3"
FINAL = "experiments/sweep_replication/agreement_result_with_extension"
RUN_LIST = "sweep_replication_x1_ext1.tsv"
EXTENSION = "sweep_replication_ext1.tsv"
META = ["tag", "task", "arm", "lam", "cond", "seed", "latent_sha256"]
COLUMNS = META + ["score_sha256"] + BATCH + BIO


def show(path, rev):
    return subprocess.check_output(["git", "-C", str(REPO), "show", f"{rev}:{path}"])


def git_file(folder, name, rev=REV, manifest="MANIFEST.sha256"):
    """Read a committed file and verify its bytes against its committed checksum."""
    hashes = dict(line.split()[::-1] for line in show(f"{folder}/{manifest}", rev).decode().splitlines() if line.strip())
    data = show(f"{folder}/{name}", rev)
    assert hashlib.sha256(data).hexdigest() == hashes[name], f"checksum mismatch: {folder}/{name}"
    return data


def run_list(name):
    return pd.read_csv(io.BytesIO(git_file("manifests", name, manifest=name + ".sha256")), sep="\t", comment="#")


def validity():
    return pd.read_csv(io.BytesIO(git_file(FINAL, "score_validity.csv")), dtype=str)


def extract(index, runs, expected=895):
    assert len(index) == len(runs) == expected, f"expected {expected} rows, found {len(index)} scores and {len(runs)} runs"
    assert index.tag.is_unique and runs.tag.is_unique, "duplicate tag in score validity or run list"
    assert set(index.tag) == set(runs.tag), "score validity tags differ from run list"
    invalid = index.loc[index.valid != "True", "tag"]
    assert invalid.empty, f"invalid score in score_validity.csv: {invalid.tolist()}"
    runs = runs.set_index("tag")
    rows = []
    for entry in index.sort_values("tag").itertuples():
        data = Path(entry.score_file).read_bytes()
        records = list(csv.DictReader(io.StringIO(data.decode())))
        assert len(records) == 1, f"{entry.score_file}: expected one score row, found {len(records)}"
        row = records[0]
        assert row["tag"] == entry.tag, f"{entry.score_file}: expected tag {entry.tag}, found {row['tag']}"
        run = runs.loc[entry.tag]
        for key in ["task", "arm", "seed"]:
            assert row[key] == getattr(entry, key) == str(run[key]), f"{entry.score_file}: inconsistent {key}"
        assert (row["experiment"] == run.experiment == "X1" and float(row["lam"]) == run.lam
                and int(row["cond"]) == run.cond), f"{entry.score_file}: fit differs from run list"
        row["score_sha256"] = hashlib.sha256(data).hexdigest()
        rows.append([row[k] for k in COLUMNS])
    return pd.DataFrame(rows, columns=COLUMNS).to_csv(index=False)


def write_outputs(outputs, check):
    for path, content in outputs.items():
        if check:
            if not path.is_file() or path.read_bytes() != content.encode():
                print(f"output differs: {path}")
                return 1
        else:
            path.write_bytes(content.encode())
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    return write_outputs({OUT: extract(validity(), run_list(RUN_LIST))}, args.check)


if __name__ == "__main__":  # pragma: no cover  # the tests call main directly
    raise SystemExit(main())
