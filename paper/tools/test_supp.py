"""Tests of the supplement helpers (run from the repository root: python -m pytest paper/tools/test_supp.py)."""
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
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

    data = mt.DATA
    for name in ("transfer_strength.csv", "single_methods.csv"):
        shutil.copyfile(data / name, tmp_path / name)
    monkeypatch.setattr(mt, "DATA", tmp_path)
    for value in (-0.00049, -0.0, 0.0, 0.00049):
        assert mt.signed(value) == "$0.000$"
    assert mt.signed(-0.00051) == "$-0.001$" and mt.signed(0.00051) == "$+0.001$"
    mt.make_s12()
    for name in ["tableS5.tex", "tableS7.tex", "tableS8.tex", "tableS12.tex"]:
        assert (tmp_path / name).read_bytes() == (ROOT / "supp" / name).read_bytes()
    assert (tmp_path / "simulation_tuned.csv").read_bytes() == (data / "simulation_tuned.csv").read_bytes()
    sim = mt.read("simulation_tuned.csv")
    assert list(sim.columns) == ["task", "cond", "method", "setting", "B", "C", "S", "S_sd", "S_minus_scvi"]
    assert list(sim.groupby(["task", "cond"], sort=False).size().items()) == [
        (("sim1", 1), 13), (("sim1", 0), 12), (("sim2", 1), 13), (("sim2", 0), 12)]
    tr = mt.read("transfer_strength.csv").set_index(["task", "cond", "family"])
    sm = mt.read("single_methods.csv").set_index(["task", "cond", "name"])
    families = {label: fam for fam, label in list(mt.PEN_LABEL.items()) + mt.TOOLS}
    names = {"scvi-tools adversary": "scvi_adv", "PCA (uncorrected)": "pca", "scANVI (labels)": "scanvi"}
    for (task, cond), group in sim.groupby(["task", "cond"]):
        omitted = {mt.REF[1 - cond]} | (set() if cond else {"scvi-tools adversary"})
        assert group.method.tolist() == [m for m in mt.ORDER if m not in omitted]
        for r in group.itertuples():
            if r.method in families:
                source = tr.loc[task, cond, families[r.method]]
                prefix = "best_"
                assert r.setting == source.best_lam
            else:
                source = sm.loc[task, cond, names.get(r.method, "none") + "|0|10"]
                prefix = ""
                assert pd.isna(r.setting)
            for metric in ["B", "C", "S", "S_sd"]:
                actual, expected = getattr(r, metric), source[prefix + metric]
                assert (pd.isna(actual) and pd.isna(expected)) or actual == expected
            if r.method == mt.REF[cond]:
                assert pd.isna(r.S_minus_scvi)
            else:
                assert r.S_minus_scvi == source[prefix + "S_minus_plain_scvi"]


def test_restored_supplement_inputs_and_notation():  # test-reason: reads the supplement sources (inputs in order, no b* anywhere), which no generator line covers
    supplement = (ROOT / "manuscript/supplement.tex").read_text()
    inputs = re.findall(r"^.*?\\input\{supp/(\w+)\}", supplement, re.MULTILINE)
    assert inputs[inputs.index("note9") + 1:][:2] == ["note10", "note11"]
    assert inputs[inputs.index("tableS9") + 1:][:3] == ["tableS10", "tableS11", "tableS12"]
    for path in [ROOT / "manuscript/main.tex", *(ROOT / "supp").rglob("*")]:
        if path.is_file():
            assert b"b^*" not in path.read_bytes(), path
