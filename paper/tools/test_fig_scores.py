"""Test of the Figure 6 script, selection score per method and real task (Pass 39; run from the repository root:
python -m pytest paper/tools/test_fig_scores.py)."""
import runpy
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import pandas as pd
import pytest

PAPER = Path(__file__).resolve().parents[1]
INPUTS = ["transfer_strength.csv", "single_methods.csv"]
PEN = ["discriminator", "reference critic", "pooled critic", "barycenter critic", "MMD", "Sinkhorn"]


def run(tmp_path, monkeypatch, alter=None):
    sys.path.insert(0, str(PAPER / "figure_scripts"))
    import figcommon
    data = tmp_path / "figure_data"
    data.mkdir()
    for name in INPUTS:
        shutil.copyfile(PAPER / "figure_data" / name, data / name)
    if alter:
        alter(data)
    monkeypatch.setattr(figcommon, "DATA", data)
    monkeypatch.setattr(figcommon, "OUT", tmp_path)
    with mpl.rc_context():
        runpy.run_path(str(PAPER / "figure_scripts/fig_scores.py"), run_name="__main__")
    return data


def test_fig_scores_points_match_inputs_and_text(tmp_path, monkeypatch):  # test-reason: the points file must be rebuilt byte for byte, equal the input tables cell by cell, and give the counts the Results text states
    data = run(tmp_path, monkeypatch)
    assert (data / "fig_scores_points.csv").read_bytes() == (PAPER / "figure_data/fig_scores_points.csv").read_bytes()
    assert all((tmp_path / f"fig_scores.{e}").stat().st_size > 0 for e in ("png", "pdf"))
    p = pd.read_csv(data / "fig_scores_points.csv", float_precision="round_trip")
    assert p.groupby("decoder").size().to_dict() == {"batch-conditioned decoder": 78, "unconditioned decoder": 42}
    ts = pd.read_csv(PAPER / "figure_data/transfer_strength.csv", float_precision="round_trip")
    key = {"discriminator": "discriminator", "reference critic": "reference", "pooled critic": "pooled",
           "barycenter critic": "barycenter", "MMD": "mmd", "Sinkhorn": "sinkhorn"}
    for _, r in p[p.method.isin(PEN)].iterrows():
        c = 1 if r.decoder.startswith("batch") else 0
        row = ts[(ts.family == key[r.method]) & (ts.task == r.task) & (ts.cond == c)].iloc[0]
        assert r.S == row.S and r.S_minus_plain_scvi == pytest.approx(row.S_minus_plain_scvi, abs=1e-12)
    b = p[(p.decoder == "batch-conditioned decoder") & p.method.isin(PEN)]
    d = b.S_minus_plain_scvi
    assert (round(d.min(), 3), round(d.max(), 3), round(d.median(), 3), int((d.abs() < 0.02).sum())) == (-0.023, 0.045, 0.006, 26)
    above = b.groupby("task").S_minus_plain_scvi.apply(lambda x: (x > 0).all())
    below = b.groupby("task").S_minus_plain_scvi.apply(lambda x: (x < 0).all())
    assert set(above[above].index) == {"lung", "immune", "atac_large"} and set(below[below].index) == {"immune_hum_mou"}
    bc = p[p.decoder == "batch-conditioned decoder"]
    assert [int((bc[bc.method == m].S_minus_plain_scvi > 0).sum()) for m in ("Harmony", "Scanorama", "sysVI")] == [1, 0, 1]


def test_fig_scores_stops_on_inconsistent_score(tmp_path, monkeypatch):  # test-reason: a selection score that is not 0.4 x batch + 0.6 x biology must stop the script
    def alter(data):
        ts = pd.read_csv(data / "transfer_strength.csv")
        ts.loc[0, "S"] += 1e-6
        ts.to_csv(data / "transfer_strength.csv", index=False)
    with pytest.raises(AssertionError):
        run(tmp_path, monkeypatch, alter)
