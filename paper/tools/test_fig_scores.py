"""Test of the score figure script, selection score per method and real task (Pass 39; tuned frame Pass 40; run from the
repository root: python -m pytest paper/tools/test_fig_scores.py)."""
import runpy
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import pandas as pd
import pytest

PAPER = Path(__file__).resolve().parents[1]
INPUTS = ["transfer_strength.csv", "single_methods.csv"]
PEN = ["JS discriminator", "reference critic", "pooled critic", "barycenter critic", "MMD", "Sinkhorn"]
KEY = {"JS discriminator": "discriminator", "reference critic": "reference", "pooled critic": "pooled",
       "barycenter critic": "barycenter", "MMD": "mmd", "Sinkhorn": "sinkhorn"}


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
        g = runpy.run_path(str(PAPER / "figure_scripts/fig_scores.py"), run_name="__main__")
    run.fig = g["fig"]
    return data


def test_fig_scores_points_match_inputs_and_text(tmp_path, monkeypatch):  # test-reason: the points file must be rebuilt byte for byte, equal the tuned scores and the tuned penalties' best strengths read from curves.csv, and give the counts the Results text states
    data = run(tmp_path, monkeypatch)
    assert (data / "fig_scores_points.csv").read_bytes() == (PAPER / "figure_data/fig_scores_points.csv").read_bytes()
    assert all((tmp_path / f"fig_scores.{e}").stat().st_size > 0 for e in ("png", "pdf"))
    p = pd.read_csv(data / "fig_scores_points.csv", float_precision="round_trip")
    assert p.groupby("panel").size().to_dict() == {"a": 90, "b": 48}
    assert not p.method.str.contains("scANVI").any()
    ts = pd.read_csv(PAPER / "figure_data/transfer_strength.csv", float_precision="round_trip")
    cv = pd.read_csv(PAPER / "figure_data/curves.csv")
    cv = cv.assign(S=0.4 * cv.B + 0.6 * cv.C)
    for _, r in p[p.method.isin(PEN)].iterrows():
        c = 1 if r.decoder.startswith("batch") else 0
        row = ts[(ts.family == KEY[r.method]) & (ts.task == r.task) & (ts.cond == c)].iloc[0]
        g = cv[(cv.task == r.task) & (cv.cond == c) & (cv.arm == KEY[r.method]) & (cv.lam > 0)]
        assert r.S == row.best_S and r.S == pytest.approx(g.S.max(), abs=1e-12)
        if c == 1:
            assert r.S_minus_conditioned_scvi == pytest.approx(row.best_S_minus_plain_scvi, abs=1e-12)
    a = p[(p.panel == "a") & p.method.isin(PEN)].S_minus_conditioned_scvi
    assert (int((a > 0).sum()), int((a < 0).sum()), round(a.median(), 3)) == (35, 1, 0.017)  # refit (a); original run (33, 3, 0.015)
    pa = p[p.panel == "a"]
    wins = {m: int((pa[pa.method == m].S_minus_conditioned_scvi > 0).sum()) for m in pa.method.unique() if m not in PEN + ["conditioned scVI"]}
    assert wins == {"scvi-tools adversary": 3, "Harmony, 10 dims (tuned)": 2, "Harmony, 50 PCs (default)": 4,
                    "Scanorama, 10 dims (tuned)": 0, "Scanorama, 100 dims (default)": 1, "sysVI, 10 dims (tuned)": 2,
                    "PCA, 10 dims": 0, "PCA, 50 dims": 1}
    b = p[(p.panel == "b") & p.method.isin(PEN)]
    assert int((b.S_minus_conditioned_scvi > 0).sum()) == 6  # refit (a); original run: Harmony 50 PCs 3, Scanorama tuned 1, panel b 7
    ref = p[p.method == "conditioned scVI"].S_minus_conditioned_scvi
    assert len(ref) == 12 and (ref == 0).all()
    assert "plain" not in " ".join(p.method) and "unconditioned scVI" in set(p.method)   # names on the figure


def test_fig_scores_stops_on_inconsistent_score(tmp_path, monkeypatch):  # test-reason: a tuned selection score that is not 0.4 x batch + 0.6 x biology must stop the script
    def alter(data):
        ts = pd.read_csv(data / "transfer_strength.csv")
        ts.loc[0, "best_S"] += 1e-6
        ts.to_csv(data / "transfer_strength.csv", index=False)
    with pytest.raises(AssertionError):
        run(tmp_path, monkeypatch, alter)


def test_fig_scores_is_the_2x2_with_one_y_scale_for_the_gains(tmp_path, monkeypatch):  # test-reason: the layout (four panels a-d) and the shared y-scale of the two gain panels (same quantity) are requirements of the figure, not of the table
    run(tmp_path, monkeypatch)
    axa, axb, axc, axd = run.fig.axes
    assert axa.get_shared_y_axes().joined(axa, axc) and axa.get_ylim() == axc.get_ylim()
    assert len(axb.patches) == 14 and len(axd.patches) == 15      # one bar per method: 6 penalties + 8 tools; unconditioned scVI + 6 + 8


def test_fig_scores_stops_on_nan_or_missing_task(tmp_path, monkeypatch):  # test-reason: new fail-loud rule: a missing task, a missing method or a NaN score must stop the script, not give a partial figure
    def nan(data):
        sm = pd.read_csv(data / "single_methods.csv")
        sm.loc[sm.index[sm.task.isin(["lung"]) & (sm.name == "none|0|10")][0], ["B", "S"]] = float("nan")
        sm.to_csv(data / "single_methods.csv", index=False)
    def no_task(data):
        ts = pd.read_csv(data / "transfer_strength.csv")
        ts[ts.task != "pancreas"].to_csv(data / "transfer_strength.csv", index=False)
    for alter in (nan, no_task):
        sub = tmp_path / alter.__name__
        sub.mkdir()
        with pytest.raises(AssertionError):
            run(sub, monkeypatch, alter)
