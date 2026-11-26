"""Retirement-list tests for the paper number ledger checker."""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_ledger as cl  # noqa: E402

P12 = ["id", "location", "written", "source", "selector", "fmt"]
RETIREMENT = ["ledger", "id", "kind", "replaced_by", "reason"]


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "paper").mkdir(parents=True)
    (root / "paper/source.csv").write_text("value\n2\n")
    write(root / "paper/old.csv", P12, [dict(id="same", location="", written="1", source="paper/source.csv",
                                             selector="col=value", fmt="d")])
    write(root / "paper/pass46_numbers.csv", P12, [dict(id="NEW_1", location="", written="2", source="paper/source.csv",
                                                          selector="col=value", fmt="d")])
    return root


def write(path, columns, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def retired(root, rows):
    write(root / cl.RETIREMENTS, RETIREMENT, rows)


def entry(**updates):
    result = dict(ledger="paper/old.csv", id="same", kind="replaced", replaced_by="NEW_1", reason="Updated claim.")
    result.update(updates)
    return result


def test_retirement_is_exact_pair_and_replaced_by_must_be_live(repo, capsys):  # test-reason: catches applying retirement by id alone when the same id occurs in another ledger
    write(repo / "paper/other.csv", P12, [dict(id="same", location="", written="1", source="paper/source.csv",
                                               selector="col=value", fmt="d")])
    retired(repo, [entry()])
    assert cl.main(["paper/old.csv", "paper/other.csv", "paper/pass46_numbers.csv", "--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "retired rows: known-stale=0, not-live=0, removed=0, replaced=1" in out
    assert "paper/old.csv: 1 values re-read, 0 pointers checked for the path only, 0 failures" in out
    assert "FAIL same: written '1' but source gives '2'" in out


@pytest.mark.parametrize("bad, message", [
    (entry(ledger="paper/missing.csv"), "no row 'same'"),
    (entry(kind="mystery", replaced_by=""), "unknown retirement kind"),
    (entry(reason="  "), "empty retirement reason"),
    (entry(replaced_by=""), "replaced_by must name a row"),
    (entry(replaced_by="NOPE"), "replaced_by must name a row"),
    (entry(kind="removed", replaced_by="NEW_1"), "replaced_by must be empty"),
])
def test_invalid_retirement_rows_are_failures(repo, capsys, bad, message):
    retired(repo, [bad])
    assert cl.main(["paper/old.csv", "paper/pass46_numbers.csv", "--root", str(repo)]) == 1
    assert message in capsys.readouterr().out


def test_duplicate_pair_and_missing_columns_are_failures(repo, capsys):
    retired(repo, [entry(), entry()])
    assert cl.main(["paper/old.csv", "paper/pass46_numbers.csv", "--root", str(repo)]) == 1
    assert "duplicate retirement paper/old.csv / same" in capsys.readouterr().out
    write(repo / cl.RETIREMENTS, ["ledger", "id"], [dict(ledger="paper/old.csv", id="same")])
    assert cl.main(["paper/old.csv", "paper/pass46_numbers.csv", "--root", str(repo)]) == 1
    assert "retirement file needs columns" in capsys.readouterr().out


def test_missing_pass46_ledger_invalidates_replaced_by(repo, monkeypatch, capsys):
    (repo / "paper/pass46_numbers.csv").unlink()
    retired(repo, [entry()])
    monkeypatch.setattr(cl, "LEDGERS", ["paper/old.csv", "paper/pass46_numbers.csv"])
    assert cl.main(["--root", str(repo)]) == 1
    assert "replaced_by must name a row" in capsys.readouterr().out


def test_missing_target_ledger_is_a_validation_failure(repo):  # test-reason: covers an unreadable ledger path in the retirement validator
    retired(repo, [entry(ledger="paper/missing.csv")])
    valid, errors, found = cl.load_retirements(cl.RETIREMENTS, ["paper/missing.csv"], repo)
    assert found and not valid and any("no row 'same'" in error for error in errors)


def test_known_stale_is_reported_even_when_row_passes(repo, capsys):
    write(repo / "paper/old.csv", P12, [dict(id="same", location="", written="2", source="paper/source.csv",
                                             selector="col=value", fmt="d")])
    retired(repo, [entry(kind="known-stale", replaced_by="", reason="Replication is stale.")])
    assert cl.main(["paper/old.csv", "paper/pass46_numbers.csv", "--root", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "retired rows: known-stale=1" in out
    assert "KNOWN-STALE paper/old.csv same: Replication is stale." in out


def test_keyed_row_failure_can_be_retired(repo, capsys):  # test-reason: checks the legacy keyed-ledger path, which does not use the pass12 row checker
    keyed = ["id", "source_file", "source_key_or_row", "source_value"]
    write(repo / "paper/keyed.csv", keyed, [dict(id="keyed", source_file="paper/gone.json", source_key_or_row="x", source_value="1")])
    retired(repo, [dict(ledger="paper/keyed.csv", id="keyed", kind="removed", replaced_by="", reason="The claim was removed.")])
    assert cl.main(["paper/keyed.csv", "paper/pass46_numbers.csv", "--root", str(repo)]) == 0
    assert "paper/keyed.csv: 0 values re-read, 0 pointers checked for the path only, 0 failures" in capsys.readouterr().out


def test_absent_retirement_file_keeps_old_checks_and_old_trees_work(repo, monkeypatch, capsys):  # test-reason: protects the pre-retirement CLI behavior on both current and older trees
    assert cl.main(["paper/old.csv", "paper/pass46_numbers.csv", "--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "ledger check: FAIL" in out and "retired rows:" not in out and "KNOWN-STALE" not in out

    write(repo / "paper/old.csv", P12, [dict(id="same", location="", written="2", source="paper/source.csv",
                                             selector="col=value", fmt="d")])
    (repo / "paper/pass46_numbers.csv").unlink()
    monkeypatch.setattr(cl, "LEDGERS", ["paper/old.csv", "paper/pass46_numbers.csv"])
    assert cl.main(["--root", str(repo)]) == 0
    assert "ledger check: OK" in capsys.readouterr().out
