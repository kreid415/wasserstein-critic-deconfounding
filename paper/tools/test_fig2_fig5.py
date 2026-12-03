"""Tests of the Figure 2 (fig2_methods.py) and Figure 5 (fig5_strong.py) scripts and the tables they write (run from the repository
root: python -m pytest paper/tools/test_fig2_fig5.py)."""
import runpy
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import pandas as pd
import pytest

PAPER = Path(__file__).resolve().parents[1]
STRONG = ["pooled", "reference", "discriminator"]


def run(script, inputs, tmp_path, monkeypatch, alter=None):
    sys.path.insert(0, str(PAPER / "figure_scripts"))
    import figcommon
    data = tmp_path / "figure_data"
    data.mkdir()
    for name in inputs:
        shutil.copyfile(PAPER / "figure_data" / name, data / name)
    if alter:
        alter(data)
    monkeypatch.setattr(figcommon, "DATA", data)
    monkeypatch.setattr(figcommon, "OUT", tmp_path)
    with mpl.rc_context():
        g = runpy.run_path(str(PAPER / "figure_scripts" / script), run_name="__main__")
    return data, g["fig"]


def edit_curves(fn):
    def alter(data):
        cv = pd.read_csv(data / "curves.csv")
        fn(cv).to_csv(data / "curves.csv", index=False)
    return alter


def test_fig5_points_are_reach_and_cost_recomputed_from_curves(tmp_path, monkeypatch):  # test-reason: the points file must be rebuilt byte for byte and equal an independent recomputation of the reach (a) and the cost at the shared strong level (b)
    def failed_seeds(cv):    # rows with n_fail > 0 are seed means of the remaining seeds: used, with the same values
        return cv.assign(n_fail=cv.n_fail.where(~((cv.task == "sim2") & (cv.arm == "sinkhorn") & (cv.lam > 0)), 1))
    data, fig = run("fig5_strong.py", ["curves.csv"], tmp_path, monkeypatch, edit_curves(failed_seeds))
    assert (data / "fig5_strong_points.csv").read_bytes() == (PAPER / "figure_data/fig5_strong_points.csv").read_bytes()
    assert all((tmp_path / f"fig5_strong.{e}").stat().st_size > 0 for e in ("png", "pdf")) and len(fig.axes) == 2
    p = pd.read_csv(data / "fig5_strong_points.csv", float_precision="round_trip")
    assert p.groupby("panel").size().to_dict() == {"a": 48, "b": 24} and p.value.notna().all()   # eight tasks
    cv = pd.read_csv(PAPER / "figure_data/curves.csv", float_precision="round_trip")
    cv = cv[cv.cond == 1]
    for r in p.itertuples():
        e = cv[cv.task == r.task]
        g = e[e.arm == r.arm]
        zero = e[e.lam == 0].iloc[0]
        if r.panel == "a":
            assert r.value == pytest.approx(g.B.max() - zero.B, abs=1e-12)
        else:
            lvl = min(e[e.arm == a].B.max() for a in STRONG)
            assert r.level == pytest.approx(lvl, abs=1e-12)
            assert r.value == pytest.approx(g.C[g.B >= lvl].max() - zero.C, abs=1e-12) and r.arm in STRONG


def test_fig5_stops_on_missing_task_penalty_or_nan(tmp_path, monkeypatch):  # test-reason: new fail-loud rule: a missing task, a missing penalty or a NaN score must stop the script, not give a partial figure
    cases = {"task": lambda cv: cv[cv.task != "lung"],
             "penalty": lambda cv: cv[~((cv.task == "lung") & (cv.arm == "mmd"))],
             "nan": lambda cv: cv.assign(B=cv.B.where(cv.index != cv.index[(cv.task == "immune") & (cv.cond == 1)][3]))}
    for name, fn in cases.items():
        sub = tmp_path / name
        sub.mkdir()
        with pytest.raises(AssertionError):
            run("fig5_strong.py", ["curves.csv"], sub, monkeypatch, edit_curves(fn))


def test_fig2_table_is_the_tuned_reading_of_the_curves(tmp_path, monkeypatch):  # test-reason: the tuned-readings table and the drawn curve rows must be rebuilt byte for byte; each tuned row must be a fitted point of curves.csv at the strength with the best selection score
    data, fig = run("fig2_methods.py", ["curves.csv", "transfer_strength.csv"], tmp_path, monkeypatch)
    for name in ("table1_tuned.csv", "fig2_tuned_points.csv"):
        assert (data / name).read_bytes() == (PAPER / "figure_data" / name).read_bytes()
    assert all((tmp_path / f"fig2_methods.{e}").stat().st_size > 0 for e in ("png", "pdf")) and len(fig.axes) == 3
    t = pd.read_csv(data / "table1_tuned.csv", float_precision="round_trip")
    assert t.method.iloc[0] == "conditioned scVI" and len(t) == 7 and "plain" not in " ".join(t.method)
    assert (t["selection score"] - (0.4 * t.batch + 0.6 * t.biology)).abs().max() < 1e-12
    assert t["selection score"].iloc[1:].is_monotonic_decreasing                  # penalties sorted by selection score
    cv = pd.read_csv(PAPER / "figure_data/curves.csv", float_precision="round_trip")
    cv = cv[(cv.task == "atac_small") & (cv.cond == 1)]
    for r in t.iloc[1:].itertuples():
        hit = cv[(cv.lam == r[2]) & (abs(cv.B - r.batch) < 1e-12) & (abs(cv.C - r.biology) < 1e-12)]
        assert len(hit) >= 1


def test_fig2_stops_on_inconsistent_strength_or_nan(tmp_path, monkeypatch):  # test-reason: new fail-loud rule: a tuned strength that is not the best selection score on the curve, or a NaN, must stop the script
    def shift(data):
        ts = pd.read_csv(data / "transfer_strength.csv")
        i = ts.index[(ts.task == "atac_small") & (ts.cond == 1) & (ts.family == "mmd")][0]
        ts.loc[i, "best_S"] += 1e-6
        ts.to_csv(data / "transfer_strength.csv", index=False)

    def nan(data):
        cv = pd.read_csv(data / "curves.csv")
        i = cv.index[(cv.task == "atac_small") & (cv.cond == 1) & (cv.arm == "mmd") & (cv.lam > 0)][0]
        cv.loc[i, "C"] = float("nan")
        cv.to_csv(data / "curves.csv", index=False)
    for alter in (shift, nan):
        sub = tmp_path / alter.__name__
        sub.mkdir()
        with pytest.raises(AssertionError):
            run("fig2_methods.py", ["curves.csv", "transfer_strength.csv"], sub, monkeypatch, alter)
