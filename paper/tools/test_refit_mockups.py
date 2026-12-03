import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figure_scripts"))
import refit_mockups as rm  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]


def test_table1_compare_and_side_by_side(tmp_path):  # test-reason: only test of the refit mock-up helpers (column naming per run, one image from three)
    datas = {}
    for r, v in zip(rm.RUNS, (0.1, 0.2, 0.3)):
        d = tmp_path / r
        d.mkdir()
        pd.DataFrame({"method": ["conditioned scVI", "MMD"], "batch": [v, v + 1]}).to_csv(d / "table1_tuned.csv", index=False)
        datas[r] = d
    rm.table1_compare(datas, tmp_path / "t.csv")
    t = pd.read_csv(tmp_path / "t.csv")
    assert list(t.columns) == ["method", "batch_orig", "batch_a", "batch_b"] and t.batch_b.tolist() == [0.3, 1.3]
    pngs = {}
    for r in rm.RUNS:
        fig, ax = plt.subplots(figsize=(1, 1))
        fig.savefig(tmp_path / f"{r}.png", dpi=300)
        plt.close(fig)
        pngs[r] = tmp_path / f"{r}.png"
    rm.side_by_side(pngs, tmp_path / "s.png")
    assert (tmp_path / "s.png").stat().st_size > 0


def test_build_writes_into_the_run_folder_not_paper_figures(tmp_path):  # test-reason: the env override must keep refit mock-ups out of paper/figures and paper/figure_data
    before = {p.name: p.stat().st_mtime for p in (PAPER / "figures").glob("fig*.png")}
    data = tmp_path / "data"
    data.mkdir()
    for f in ("curves", "transfer_strength", "single_methods", "metric_scores", "training_time"):    # fig_scores.py, fig4.py and the schematic read metric_scores.csv and training_time.csv since the to-do pass
        (data / f"{f}.csv").write_bytes((PAPER / "figure_data" / f"{f}.csv").read_bytes())
    pngs = rm.build("a", data, tmp_path / "out")
    assert all(p.is_file() for p in pngs.values()) and (data / "table1_tuned.csv").is_file()
    assert before == {p.name: p.stat().st_mtime for p in (PAPER / "figures").glob("fig*.png")}
