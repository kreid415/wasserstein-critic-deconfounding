"""Test of the score figure script (main Figure 6, selection score per method and task, eight tasks; run from the repository root:
python -m pytest paper/tools/test_fig_scores.py)."""
import runpy
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

PAPER = Path(__file__).resolve().parents[1]
BATCH = ["ASW_label/batch", "PCR_batch", "graph_conn", "kBET", "iLISI"]
BIO = ["NMI_cluster/label", "ARI_cluster/label", "ASW_label", "cell_cycle_conservation", "isolated_label_F1",
       "isolated_label_silhouette", "cLISI", "trajectory"]
KEY = {"JS discriminator": "discriminator", "reference critic": "reference", "pooled critic": "pooled",
       "barycenter critic": "barycenter", "MMD": "mmd", "Sinkhorn": "sinkhorn"}
FIXED = {"scvi-tools adversary": "scvi_adv|0|10", "Harmony, 50 PCs (default)": "harmony|2|50", "Scanorama, 100 dims (default)": "scanorama|20|100",
         "PCA, 50 dims": "pca|0|50", "PCA, 10 dims": "pca|0|10", "scANVI": "scanvi|0|10"}
TUNED = {"Harmony, 10 dims (tuned)": "harmony", "Scanorama, 10 dims (tuned)": "scanorama", "sysVI, 10 dims (tuned)": "sysvi"}
C, U = "batch-conditioned decoder", "unconditioned decoder"
TASKS = ["atac_large", "immune", "pancreas", "lung", "atac_small", "immune_hum_mou", "sim1", "sim2"]


def run(tmp_path, monkeypatch, alter=None):
    sys.path.insert(0, str(PAPER / "figure_scripts"))
    import figcommon
    data = tmp_path / "figure_data"
    data.mkdir()
    shutil.copyfile(PAPER / "figure_data/metric_scores.csv", data / "metric_scores.csv")
    if alter:
        alter(data)
    monkeypatch.setattr(figcommon, "DATA", data)
    monkeypatch.setattr(figcommon, "OUT", tmp_path)
    with mpl.rc_context():
        g = runpy.run_path(str(PAPER / "figure_scripts/fig_scores.py"), run_name="__main__")
    run.fig = g["fig"]
    return data


def recomputed(tool_or_penalty, dec, task, s):
    """Selection score of a drawn row, from the per-fit scores s (seed means per task, decoder, arm, strength and setting)."""
    s = s[s.task == task]
    if tool_or_penalty == "unconditioned scVI":
        return s[(s.arm == "none") & (s.cond == 0)].S.iloc[0]
    if tool_or_penalty in KEY:
        return s[(s.arm == KEY[tool_or_penalty]) & (s.cond == int(dec == C)) & (s.lam > 0)].S.max()
    if tool_or_penalty in FIXED:
        return s[s.setting == FIXED[tool_or_penalty]].S.iloc[0]
    return s[(s.arm == TUNED[tool_or_penalty]) & s.setting.str.endswith("|10")].S.max()


def test_fig_scores_points_are_the_tuned_scores_recomputed_from_the_fits(tmp_path, monkeypatch):  # test-reason: the points file must be rebuilt byte for byte and equal an independent recomputation of every drawn score (tuned penalty on each decoder, unconditioned scVI, eight tools, scANVI) from metric_scores.csv; the sweep analysis's tuned scores must agree
    data = run(tmp_path, monkeypatch)
    assert (data / "fig_scores_points.csv").read_bytes() == (PAPER / "figure_data/fig_scores_points.csv").read_bytes()
    assert all((tmp_path / f"fig_scores.{e}").stat().st_size > 0 for e in ("png", "pdf"))
    q = pd.read_csv(data / "fig_scores_points.csv", float_precision="round_trip")
    assert list(q.columns) == ["decoder", "method", "task", "d"] and len(q) == 184 and q.d.notna().all()
    assert set(q.task) == set(TASKS) and set(q.decoder) == {C, U}
    assert set(q[q.decoder == U].method) == set(KEY) | {"unconditioned scVI", "scANVI"}
    assert set(q[q.decoder == C].method) == set(KEY) | set(FIXED) | set(TUNED)
    assert "plain" not in " ".join(q.method)
    m = pd.read_csv(PAPER / "figure_data/metric_scores.csv")
    m["S"] = 0.4 * m[BATCH].mean(axis=1) + 0.6 * m[BIO].mean(axis=1)
    s = m.groupby(["task", "cond", "arm", "lam", "setting"], as_index=False).S.mean()
    for r in q.itertuples():
        base = s[(s.task == r.task) & (s.arm == "none") & (s.cond == 1)].S.iloc[0]
        assert r.d == pytest.approx(recomputed(r.method, r.decoder, r.task, s) - base, abs=1e-12), r
    scanvi = q[q.method == "scANVI"].pivot(index="task", columns="decoder", values="d")
    assert (scanvi[C] == scanvi[U]).all()                      # scANVI has one value per task, drawn for both decoders
    ts = pd.read_csv(PAPER / "figure_data/transfer_strength.csv")   # tables of the sweep analysis (the rows with excluded fits differ by design)
    for r in q[q.method.isin(KEY) | q.method.isin(TUNED)].itertuples():
        row = ts[(ts.family == (KEY.get(r.method) or TUNED[r.method])) & (ts.task == r.task) & (ts.cond == int(r.decoder == C))]
        if (r.task, r.method, r.decoder) != ("sim2", "Sinkhorn", C):
            assert len(row) == 1 and recomputed(r.method, r.decoder, r.task, s) == pytest.approx(row.best_S.iloc[0], abs=1e-9), r


def test_fig_scores_is_eight_panels_with_one_x_scale_arrows_for_outliers_and_no_shading(tmp_path, monkeypatch):  # test-reason: the layout (eight task panels in the order of the figure, one shared x scale -0.2 to 0.1, rows on one shared y axis, no shading of simulated tasks) and the arrow drawn for every value outside the scale are requirements of the figure, not of the table
    data = run(tmp_path, monkeypatch)
    axes = run.fig.axes
    assert [a.get_title(loc="left").replace("\n", " ") for a in axes] == ["ATAC large", "immune", "pancreas", "lung", "ATAC small",
                                                                 "human–mouse immune", "simulation 1", "simulation 2"]
    assert all(a.get_xlim() == axes[0].get_xlim() for a in axes) and np.allclose(axes[0].get_xlim(), (-0.22, 0.12))
    assert all(axes[0].get_shared_y_axes().joined(axes[0], a) for a in axes) and len(axes[0].get_yticklabels()) == 16     # unconditioned scVI, six penalties, eight tools, scANVI
    assert not any(a.patches for a in axes)                        # no axvspan: the simulated tasks are not shaded
    q = pd.read_csv(data / "fig_scores_points.csv")
    drawn = q[~((q.method == "scANVI") & (q.decoder == U))]       # scANVI is drawn once per task
    out = int(((drawn.d < -0.2) | (drawn.d > 0.1)).sum())
    assert out > 0 and sum(bool(t.get_text()) and t.get_text() != "" and t.get_text()[0] in "+−" for a in axes for t in a.texts) == out


@pytest.mark.parametrize("alter", [
    lambda m: m[m.task != "pancreas"],                                                # a task without fits
    lambda m: m.assign(kBET=m.kBET.where(m.index != m.index[(m.task == "lung") & (m.arm == "none")][0]))])   # a missing batch metric
def test_fig_scores_stops_on_nan_or_missing_task(tmp_path, monkeypatch, alter):  # test-reason: fail-loud rule: a missing task or a NaN batch metric must stop the script, not give a partial figure
    def edit(data):
        alter(pd.read_csv(data / "metric_scores.csv")).to_csv(data / "metric_scores.csv", index=False)
    with pytest.raises(ValueError):
        run(tmp_path, monkeypatch, edit)
