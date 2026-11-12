"""Pass 35 (2026-11-12): the copy script of paper/figure_data and the relaxed Table S10 check of check_conversion.py
(run from the repository root: python -m pytest paper/tools/test_pass35.py)."""
import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
PAPER = TOOLS.parent
sys.path.insert(0, str(PAPER / "figure_scripts"))
import copy_sweep_tables as cst  # noqa: E402

spec = importlib.util.spec_from_file_location("check_conversion", PAPER / "manuscript/check_conversion.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def test_copy_checks_the_source_and_rewrites_only_its_manifest_line(tmp_path):  # test-reason: the only test of copy_sweep_tables.py; catches a copy of a source that differs from its run's manifest, a write before that check, a duplicated or misplaced manifest line, and a rewritten line of another file
    src, data = tmp_path / "run", tmp_path / "figure_data"
    (src / "tables").mkdir(parents=True)
    data.mkdir()
    (src / "tables/t.csv").write_text("new\n")
    (src / "notes.md").write_text("no record\n")
    (src / "MANIFEST.sha256").write_text(f"{hashlib.sha256(b'new' + bytes([10])).hexdigest()}  tables/t.csv\n")
    (data / "t.csv").write_text("old\n")
    (data / "keep.csv").write_text("keep\n")
    (data / "MANIFEST.sha256").write_text(f"{'0' * 64}  t.csv\n{cst.sha(data / 'keep.csv')}  keep.csv\n")
    cst.copy(src, "tables/t.csv", "t.csv", data)                         # replaced in place, other lines untouched
    cst.copy(src, "notes.md", "sub/notes.md", data, manifest=None)       # no record: copied and added at the end
    assert (data / "t.csv").read_text() == "new\n" and (data / "sub/notes.md").read_text() == "no record\n"
    assert (data / "MANIFEST.sha256").read_text().splitlines() == [
        f"{cst.sha(data / 't.csv')}  t.csv", f"{cst.sha(data / 'keep.csv')}  keep.csv", f"{cst.sha(data / 'sub/notes.md')}  sub/notes.md"]
    cst.copy(data, "keep.csv", "kept.csv", data, manifest=data / "MANIFEST.sha256")   # checked against another manifest's line
    (src / "tables/t.csv").write_text("changed after the run\n")
    before = (data / "MANIFEST.sha256").read_text()
    with pytest.raises(SystemExit, match="differs from its line"):
        cst.copy(src, "tables/t.csv", "t.csv", data)
    assert (data / "t.csv").read_text() == "new\n" and (data / "MANIFEST.sha256").read_text() == before   # nothing written


def test_table_s10_check_allows_only_the_caption_and_scanorama_row(tmp_path, monkeypatch):  # test-reason: the only test of check_conversion.py; catches the relaxed check passing a change outside the two lines Pass 35 changed, or failing the committed table
    fails = []
    cc.check_table_s10(fails)
    assert fails == []                                                   # the committed table against the frozen outline
    outline = tmp_path / "outline.tex"
    lines = ["intro", r"\begin{table}[t]", r"\caption{Direct biology check (old words.}", r"\label{tab:s10}",
             r"Harmony & -- & $-0.158$ \\", r"Scanorama & -- & $-0.058$ \\", r"\end{table}", "rest"]
    outline.write_text("\n".join(lines))
    monkeypatch.setattr(cc, "OUTLINE", outline)
    monkeypatch.setattr(cc, "S10", tmp_path / "tableS10.tex")
    table = lines[1:7]
    for changed, ok in [({}, True), ({1: r"\caption{Direct biology check (new words.}", 4: r"Scanorama & -- & $-0.059$ \\"}, True),
                        ({3: r"Harmony & -- & $-0.157$ \\"}, False), ({4: r"PCA & -- & $-0.059$ \\"}, False), ({6: "extra line"}, False)]:
        new = [changed.get(i, ln) for i, ln in enumerate(table)] + ([changed[6]] if 6 in changed else [])
        (tmp_path / "tableS10.tex").write_text("\n".join(new) + "\n")
        fails = []
        cc.check_table_s10(fails)
        assert (fails == []) == ok, changed
