"""Tests of the Pass 24 figure scripts fig3.py, fig4.py, figS7.py (main figures since Pass 40) and figS8.py (run from the repository root:
python -m pytest paper/tools/test_pass24_figures.py)."""
import runpy
import sys
from pathlib import Path

import matplotlib as mpl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figure_scripts"))
import figcommon  # noqa: E402


def run_script(stem, tmp_path, monkeypatch):
    """Run figure_scripts/<stem>.py into tmp_path; return the figure, the sorted names of the CSV files read and the real read_csv."""
    read, real_read_csv = [], pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda p, *a, **k: read.append(Path(p).name) or real_read_csv(p, *a, **k))
    monkeypatch.setattr(figcommon, "OUT", tmp_path)
    with mpl.rc_context():  # the scripts apply the paper's plot style
        fig = runpy.run_path(str(ROOT / "figure_scripts" / f"{stem}.py"), run_name="__main__")["fig"]
    assert (tmp_path / f"{stem}.png").stat().st_size > 0 and (tmp_path / f"{stem}.pdf").stat().st_size > 0
    return fig, sorted(read), real_read_csv


def test_fig3_is_strongest_dots_over_frontiers(tmp_path, monkeypatch):  # test-reason: runs fig3.py, which no other test runs; Pass 40 moved the strongest-setting dots here as panels a-b over the frontiers c-d; catches a lost row of panels, a missing task dot or a strongest setting that is not each penalty's largest fitted strength
    fig, read, real_read_csv = run_script("fig3", tmp_path, monkeypatch)
    assert read == ["curves.csv", "pareto_frontier_median.csv"]
    assert len(fig.axes) == 4 and fig.get_size_inches()[1] < 6.0
    assert [t.get_text() for t in fig.texts if len(t.get_text()) == 1] == ["a", "b", "c", "d"]
    pts = real_read_csv(figcommon.DATA / "fig3_strongest_points.csv")
    cv = real_read_csv(figcommon.DATA / "curves.csv")
    assert len(pts) == 2 * 6 * len(figcommon.REAL_TASKS)
    top = cv[cv.task.isin(figcommon.REAL_TASKS)].groupby(["task", "cond", "arm"]).lam.max()
    assert all(top[(r.task, r.cond, r.arm)] == r.lam for r in pts.itertuples())


def test_fig4_is_the_per_task_placement_panels_and_summary(tmp_path, monkeypatch):  # test-reason: runs fig4.py, which no other test runs; catches a lost task panel, a missing summary panel g, scANVI coming back, or a summary median that is not the median of the drawn task points
    fig, read, real_read_csv = run_script("fig4", tmp_path, monkeypatch)
    assert read == ["single_methods.csv", "transfer_strength.csv"]
    assert len(fig.axes) == len(figcommon.REAL_TASKS) + 1
    pts = real_read_csv(figcommon.DATA / "fig4_points.csv")
    assert not pts.method.str.contains("scANVI").any() and pts.groupby("method").size().eq(6).all()
    assert pts.method.nunique() == 1 + 6 + 8
    med = pts.groupby("method")[["dB", "dC"]].median()
    drawn = {tuple(round(v, 12) for v in l.get_xydata()[0]) for l in fig.axes[-1].lines if len(l.get_xydata()) == 1}
    assert all((round(r.dB, 12), round(r.dC, 12)) in drawn for r in med.itertuples())


def test_figS7_is_biology_at_bstar_with_seed_error_bars(tmp_path, monkeypatch):  # test-reason: runs figS7.py, which no other test runs; Pass 40 kept only the b* dots and added leave-one-seed-out bars; catches the strongest-setting dots coming back or a bar that is not plus and minus loso_se
    fig, read, real_read_csv = run_script("figS7", tmp_path, monkeypatch)
    assert read == ["curves.csv", "ranking_pairs.csv"]
    assert len(fig.axes) == 2
    pts = real_read_csv(figcommon.DATA / "figS7_points.csv")
    rp = real_read_csv(figcommon.DATA / "ranking_pairs.csv")
    assert len(pts) == len(rp[rp.task.isin(figcommon.REAL_TASKS) & rp["rank"].notna()])
    bars = [l.get_xdata() for ax in fig.axes for l in ax.lines if len(l.get_xdata()) == 2 and l.get_xdata()[0] != l.get_xdata()[1]
            and l.get_linewidth() == 0.9]                    # the error bars; the row separators are 0.5 wide
    assert len(bars) == len(pts)
    assert sorted(round(b[1] - b[0], 12) for b in bars) == sorted(round(2 * s, 12) for s in pts.loso_se)
    dots = [l for ax in fig.axes for l in ax.lines if l.get_marker() == "o"]
    assert len(dots) == len(pts)                         # one dot per task and penalty: no open strongest-setting dots


def test_figS8_shows_every_hypervolume_point(tmp_path, monkeypatch):  # test-reason: runs figS8.py, which no other test runs; catches points clipped by the x limit (the old fixed limit of 0.13 hid values up to 0.20)
    fig, read, real_read_csv = run_script("figS8", tmp_path, monkeypatch)
    assert read == ["pareto_frontier.csv"]
    assert len(fig.axes) == 2
    hv = real_read_csv(figcommon.DATA / "pareto_frontier.csv")
    hv = hv[hv.task.isin(figcommon.REAL_TASKS)].hypervolume_to_common
    assert hv.max() > 0.13 and hv.max() < fig.axes[0].get_xlim()[1]
    assert sum(len(c.get_offsets()) for ax in fig.axes for c in ax.collections) == len(hv)
