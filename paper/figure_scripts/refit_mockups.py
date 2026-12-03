#!/usr/bin/env python
"""Mock-ups of the five main figures from the original run, refit (a) and refit (b) (count-only refit, 2026-11-26).

For each run the data figures are rebuilt by their own scripts (fig2_methods.py, fig_scores.py, fig4.py, fig5_strong.py) with
WCD_FIGURE_DATA and WCD_FIGURE_OUT pointing at that run's folder, then the three images of a figure are put side by side.
Figure 1 (schematic) reads no data and is not rebuilt. Table 1 (table1_tuned.csv, written by fig2_methods.py) is compared in
table1_tuned_compare.csv. Nothing in paper/figures is overwritten.
Usage (repository root): python paper/figure_scripts/refit_mockups.py ORIG_DATA A_DATA B_DATA OUT_DIR
  ORIG_DATA, A_DATA, B_DATA: folders holding curves.csv, transfer_strength.csv, single_methods.csv and, since the to-do pass (fig_scores.py and
    fig4.py read the fits), metric_scores.csv and training_time.csv (derived csv files are written there)
  OUT_DIR: receives <run>/figN.png for each run, fig*_orig_a_b.png (side by side) and table1_tuned_compare.csv
"""
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
FIGURES = {"fig2_methods": "fig2_methods.py", "fig_scores": "fig_scores.py", "fig4": "fig4.py", "fig5_strong": "fig5_strong.py"}
RUNS = {"orig": "Original run\n(biology = mean of the metrics that exist)",
        "a": "Count-only refit, rule (a)\n(biology = mean of the metrics that exist)",
        "b": "Count-only refit, rule (b)\n(isolated-label metrics dropped for every task)"}


def build(run, data, out):
    """Run the four figure scripts for one run; return {figure: png path}."""
    env = dict(os.environ, WCD_FIGURE_DATA=str(data), WCD_FIGURE_OUT=str(Path(out) / run))
    for stem, script in FIGURES.items():
        subprocess.run([sys.executable, str(HERE / script)], env=env, check=True)
    return {stem: Path(out) / run / f"{stem}.png" for stem in FIGURES}


def side_by_side(pngs, dest):
    """pngs = {run: path}; one row of three images with a header per column."""
    imgs = {r: mpimg.imread(p) for r, p in pngs.items()}
    h = max(i.shape[0] for i in imgs.values()) / 300
    w = sum(i.shape[1] for i in imgs.values()) / 300
    fig, axs = plt.subplots(1, len(imgs), figsize=(w, h + 0.9), gridspec_kw={"width_ratios": [i.shape[1] for i in imgs.values()]})
    for ax, (r, im) in zip(axs, imgs.items()):
        ax.imshow(im)
        ax.set_axis_off()
        ax.set_title(RUNS[r], loc="left", fontsize=13)
    fig.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close(fig)


def table1_compare(datas, dest):
    """table1_tuned.csv of the three runs, one row per method; columns <measure>_<run>."""
    parts = []
    for r, d in datas.items():
        t = pd.read_csv(Path(d) / "table1_tuned.csv").set_index("method")
        t.columns = [f"{c}_{r}" for c in t.columns]
        parts.append(t)
    pd.concat(parts, axis=1).reset_index().to_csv(dest, index=False)


def main(datas, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    built = {r: build(r, d, out) for r, d in datas.items()}
    for stem in FIGURES:
        side_by_side({r: built[r][stem] for r in datas}, out / f"{stem}_orig_a_b.png")
    table1_compare(datas, out / "table1_tuned_compare.csv")


if __name__ == "__main__":  # pragma: no cover  # command-line entry; build, side_by_side and table1_compare are tested
    main(dict(zip(RUNS, sys.argv[1:4])), sys.argv[4])
