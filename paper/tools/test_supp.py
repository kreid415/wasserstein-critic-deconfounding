"""Tests of the supplement helpers (run from the repository root: python -m pytest paper/tools/test_supp.py)."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figure_scripts"))
sys.path.insert(0, str(ROOT / "tools"))
import scaling_checks as sc  # noqa: E402
import make_supp_tables as mt  # noqa: E402


def test_ranks_ties_and_unreached():
    r = sc.ranks({"a": 0.9, "b": 0.8, "c": 0.8, "d": None, "e": None})
    assert r == {"a": 1.0, "b": 2.5, "c": 2.5, "d": 4.5, "e": 4.5}      # tied penalties and penalties that do not reach b* share places


def test_reading_interpolates_first_crossing_and_none_when_unreached():
    curve = [(0.0, 0.2, 0.9), (1.0, 0.6, 0.7), (3.0, 0.4, 0.5), (10.0, 0.8, 0.3)]     # crosses 0.5 twice: the first crossing counts
    assert sc.reading(curve, 0.5) == pytest.approx(0.75)
    assert sc.reading(curve, 0.9) is None


def test_kendall_variant_b():
    assert sc.kendall([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert sc.kendall([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_tuned_tables_match_the_scores_of_figure_3_and_cite_each_other_by_label(tmp_path, monkeypatch):  # test-reason: runs the table generator no other test runs; catches a table cell that differs from the Figure 3 score or a hard-coded table number
    monkeypatch.setattr(mt, "OUT", tmp_path)
    assert mt.check_fig_scores() >= 60
    cond, uncond = mt.make_table(1), mt.make_table(0)
    s5, s7 = (tmp_path / "tableS5.tex").read_text(), (tmp_path / "tableS7.tex").read_text()
    assert r"\label{tab:4}" in s7 and r"\label{tab:s7}" in s5 and s5.count(r"Table~\ref{tab:4}") == 2
    assert "Plain scVI" not in s5 + s7 and "Conditioned scVI" in cond and "Unconditioned scVI" in uncond
    assert not re.search(r"\d\.\d{3} \(", cond)            # one tuned score per cell, no transferred score with a bracketed best
    above = mt.make_s8()
    assert above["none|0|10"] == 0 and (tmp_path / "tableS8.tex").is_file()
