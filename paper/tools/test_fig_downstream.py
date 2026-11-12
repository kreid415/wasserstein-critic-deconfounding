"""Test of the Figure 5 script, downstream biology (Pass 37; run from the repository root: python -m pytest paper/tools/test_fig_downstream.py)."""
import json
import runpy
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import pandas as pd
import pytest

PAPER = Path(__file__).resolve().parents[1]
INPUTS = ["label_transfer.csv", "low_signal_pairs.csv", "figS3_values.csv", "res5_biology.json", "transfer_strength.csv",
          "biology_check_first_crossing/tables/summary.csv"]


@pytest.mark.parametrize("bad", [False, True])
def test_fig_downstream_points_and_checks(tmp_path, monkeypatch, bad):  # test-reason: runs fig_downstream.py on copies of its inputs; the good run must rebuild the committed points file, whose summaries are the Table S10 means and the figS3.py medians, and an altered Table S10 mean must stop it
    sys.path.insert(0, str(PAPER / "figure_scripts"))
    import figcommon
    data = tmp_path / "figure_data"
    for name in INPUTS:
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PAPER / "figure_data" / name, data / name)
    if bad:
        res5 = json.loads((data / "res5_biology.json").read_text())
        res5["rows"][0]["purity_diff"] += 1e-9
        (data / "res5_biology.json").write_text(json.dumps(res5))
    monkeypatch.setattr(figcommon, "DATA", data)
    monkeypatch.setattr(figcommon, "OUT", tmp_path)
    with mpl.rc_context():
        if bad:
            with pytest.raises(AssertionError, match="purity_diff"):
                runpy.run_path(str(PAPER / "figure_scripts/fig_downstream.py"), run_name="__main__")
            return
        runpy.run_path(str(PAPER / "figure_scripts/fig_downstream.py"), run_name="__main__")
    assert (data / "fig_downstream_points.csv").read_bytes() == (PAPER / "figure_data/fig_downstream_points.csv").read_bytes()
    assert all((tmp_path / f"fig_downstream.{e}").stat().st_size > 0 for e in ("png", "pdf"))
    pts = pd.read_csv(data / "fig_downstream_points.csv", float_precision="round_trip")
    summ = pts[pts.kind == "summary"].set_index(["panel", "method", "decoder"]).value
    rows = {(r["method"], r["decoder"]): r for r in json.loads((PAPER / "figure_data/res5_biology.json").read_text())["rows"]}
    for (panel, m, dec), g in pts[(pts.kind == "point") & (pts.panel != "a")].groupby(["panel", "method", "decoder"]):
        assert g.value.mean() == pytest.approx(rows[(m, dec)][g.measure.iloc[0]], abs=1e-12) == summ[(panel, m, dec)]
    s3 = pd.read_csv(PAPER / "figure_data/figS3_values.csv", float_precision="round_trip")
    s3 = s3[(s3.celltype == "macro F1") & ~((s3.task == "immune") & (s3.cond == 1))]
    med = s3.groupby(["arm", "cond"])["diff"].median()
    a = summ["a"]
    assert len(a) == 12 and all(v == med[(m, 1 if dec == "conditioned" else 0)] for (m, dec), v in a.items())
    assert pts.groupby("panel").size().to_dict() == {"a": 84, "b": 119, "c": 85, "d": 85}   # 12 or 17 groups of 6 tasks (a, b) or 4 tasks (c, d), plus one tick each
