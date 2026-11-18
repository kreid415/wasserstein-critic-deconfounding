"""First-crossing biology summaries, provenance checks, Table S10 and Figure S3."""
import json
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import biology_check_table as bio
import check_ledger as cl
from accept_changes import accept



def test_ledger_mean_uses_only_selected_rows():  # test-reason: known mean of unequal selected values distinguishes the new mean selector from min, max, sum, median and an unfiltered mean
    text = "method,value\na,1\na,2\na,9\nb,100\n"
    assert cl.evaluate(text, "where=method==a ; col=value ; agg=mean", {}) == 4


def test_figs3_reads_rebuilt_types_and_renders(tmp_path, monkeypatch):  # test-reason: runs Figure S3, which had no test; ensures every first-crossing column still plots, both formats are written and figS3_values.csv holds the plotted differences (Pass 37: the macro-F1 medians are drawn by Figure 5a, test_fig_downstream.py)
    scripts = bio.DATA.parent / "figure_scripts"
    sys.path.insert(0, str(scripts))
    import figcommon
    data = tmp_path / "figure_data"                     # the script writes figS3_values.csv next to its inputs: keep the repository copy untouched
    data.mkdir()
    for name in ("label_transfer_types.csv", "label_transfer.csv", "low_signal_pairs.csv"):
        shutil.copyfile(bio.DATA / name, data / name)
    monkeypatch.setattr(figcommon, "OUT", tmp_path)
    monkeypatch.setattr(figcommon, "DATA", data)
    with mpl.rc_context():
        result = runpy.run_path(str(scripts / "figS3.py"), run_name="__main__")
    fig = result["fig"]
    assert len(fig.axes) == 7                           # six heat maps, one colour bar (Pass 37: panels a and b are Figure 5a)
    for ax in fig.axes[:6]:                             # 2 plain-F1 columns + 13 method columns per task
        assert sum(np.asarray(m.get_array()).shape[1] for m in ax.collections) == 15
    for ext in ("png", "pdf"):
        assert (tmp_path / f"figS3.{ext}").stat().st_size > 0
    v = pd.read_csv(data / "figS3_values.csv")
    assert list(v.columns) == ["cond", "task", "arm", "celltype", "f1", "f1_plain", "diff"] and len(v) == 1092
    assert (v["diff"] - (v.f1 - v.f1_plain)).abs().max() < 1e-12
    types = v[v.celltype != "macro F1"]
    drawn = np.sort(np.concatenate([np.asarray(m.get_array()).ravel() for ax in fig.axes[:6] for m in ax.collections if m.get_cmap().name == "RdBu"]))
    assert drawn == pytest.approx(np.sort(types["diff"].to_numpy()), abs=1e-12)          # the heat maps draw exactly the table's per-type differences
    assert (data / "figS3_values.csv").read_bytes() == (bio.DATA / "figS3_values.csv").read_bytes()   # Figure 5a checks its medians against this file


def test_table_s10_tracked_cells_do_not_span_columns():  # test-reason: a word diff once wrapped several cells in one tracked-change argument, which breaks the tracked PDF build only
    tex = (bio.DATA.parent / "outline.tex").read_text()
    block = tex[tex.index("Method & Decoder & Purity diff."):]
    block = block[:block.index(r"\bottomrule")]
    args = re.findall(r"\\(?:replaced|added|deleted)\[id=P24\]((?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})+)", block)
    assert args, "no tracked cells found"
    assert not any("&" in a for a in args), args
    import pass24_edits as p24
    assert p24.track_row("A & $-0.1$ & 2 \\\\", "A & $-0.2$ & 2 \\\\") == "A & \\replaced[id=P24]{$-0.2$}{$-0.1$} & 2 \\\\"
    assert accept(p24.track_row("& x & 1 \\\\", "& y & 1 \\\\")) == "& y & 1 \\\\"
