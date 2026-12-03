"""Tests of the figure scripts fig4.py (main Figure 4 since the Pass 42 redraft), figS7.py (main figures since Pass 40) and figS8.py (run from the repository root:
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


def test_fig4_is_the_median_panel_and_the_training_time_panel(tmp_path, monkeypatch):  # test-reason: runs fig4.py, which no other test runs; catches a lost panel, scANVI coming back into panel a, a name other than conditioned scVI / JS discriminator, a median that is not the median of the task points, and a training-time dot or bar that is not a ratio of training_time.csv
    fig, read, real_read_csv = run_script("fig4", tmp_path, monkeypatch)
    assert read == ["metric_scores.csv", "training_time.csv"]
    assert len(fig.axes) == 2
    pts = real_read_csv(figcommon.DATA / "fig4_points.csv")
    assert list(pts.columns) == ["method", "task", "B", "C", "dB", "dC"] and set(pts.task) == set(figcommon.ALL_TASKS)
    assert not pts.method.str.contains("scANVI").any() and pts.groupby("method").size().eq(8).all()
    assert pts.method.nunique() == 1 + 6 + 5 and "conditioned scVI" in set(pts.method) and "JS discriminator" in set(pts.method)
    assert not pts.method.str.startswith("plain").any() and (pts[pts.method == "conditioned scVI"][["dB", "dC"]] == 0).all().all()
    med = pts[pts.method != "conditioned scVI"].groupby("method")[["dB", "dC"]].median()
    drawn = {tuple(round(v, 12) for v in l.get_xydata()[0]) for l in fig.axes[0].lines if len(l.get_xydata()) == 1}
    assert drawn == {(0.0, 0.0)} | {(round(r.dB, 12), round(r.dC, 12)) for r in med.itertuples()}   # the star and the 11 medians
    tt = real_read_csv(figcommon.DATA / "training_time.csv")
    dots = [l for l in fig.axes[1].lines if l.get_marker() == "o"]
    bars = [l for l in fig.axes[1].lines if l.get_marker() == "|"]
    assert len(dots) == len(bars) == 9 and all(len(l.get_xdata()) == 8 for l in dots)
    assert sorted(round(x, 12) for l in dots for x in l.get_xdata()) == sorted(round(x, 12) for x in tt[tt.method != "none"].ratio)
    assert sorted(round(float(l.get_xdata()[0]), 12) for l in bars) == sorted(round(x, 12) for x in tt[tt.method != "none"].groupby("method").ratio.median())


def test_figS_value_grids_print_every_value_of_fig4_points_without_label_overlap(tmp_path, monkeypatch):  # test-reason: runs figS_value_grids.py, which no other test runs; catches a printed value that is not the table's value to three decimals, a grid with a missing cell, a colour scale that is clipped at another value or differs between the grids, and overlapping task labels (the overlap check of the figure scripts skips tick labels)
    fig, read, real_read_csv = run_script("figS_value_grids", tmp_path, monkeypatch)
    assert read == ["fig4_points.csv"] and len(fig.axes) == 2
    pts = real_read_csv(figcommon.DATA / "fig4_points.csv")
    pts = pts[pts.method != "conditioned scVI"]
    fig.canvas.draw()
    for ax, col in zip(fig.axes, ("dB", "dC")):
        grid = pts.pivot(index="method", columns="task", values=col).loc[pts.method.unique(), figcommon.ALL_TASKS]
        want = ["0.000" if abs(v) < 0.0005 else f"{v:+.3f}".replace("-", "−") for v in grid.to_numpy().ravel()]
        assert [t.get_text() for t in ax.texts] == want and len(want) == 11 * 8
        assert [t.get_text() for t in ax.get_xticklabels()] == [figcommon.TASK_LABEL[t] for t in figcommon.ALL_TASKS]
        boxes = [t.get_window_extent() for t in ax.get_xticklabels()]
        assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
        im = ax.images[0]
        assert im.norm.vmin == -0.1 and im.norm.vmax == 0.1 and im.norm.vcenter == 0 and abs(im.get_array()).max() <= 0.1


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
