#!/usr/bin/env bash
# Rebuild the five main figures (PNG 300 dpi + PDF in paper/figures/; Figure 1 also SVG) and the supplement figure fig2.png from paper/figure_data/.
# Run from the repository root. Every derived table is written by the script of its figure from sources already in paper/figure_data
# (metric_scores.csv, curves.csv, transfer_strength.csv, single_methods.csv), so rerunning this file after new fits regenerates every figure and table.
# Pass 42 (redraft): main Figures 1-5 are fig1.py (schematic), fig2_methods.py (also table1_tuned.csv), fig_scores.py (2 x 2 scores),
# fig4.py (batch against biology) and fig5_strong.py (strong settings). The matched batch level b*, the downstream-biology figure and the
# former per-task placement and strongest-setting figures are no longer main figures; their scripts and images are removed (git history only).
# fig2.py (rank figure at b*) is still run because the supplement includes figures/fig2.png.
# Environment: Python, matplotlib, pandas, numpy (versions in figure_scripts/ENVIRONMENT.txt). The only random numbers are the
# fixed-seed point clouds of the Figure 1 schematic (RNG_SEED in fig1.py) and the fixed-seed jitter of the dots in Figure 5 (default_rng(0)).
set -euo pipefail
cd "$(dirname "$0")/../.."
(cd paper/figure_data && sha256sum -c MANIFEST.sha256)
python paper/figure_scripts/fig1.py             # Figure 1: study schematic (fig1.png, fig1.pdf, fig1.svg); reads no data
python paper/figure_scripts/fig2_methods.py     # Figure 2: scores against penalty strength on ATAC small; writes fig2_tuned_points.csv and table1_tuned.csv
python paper/figure_scripts/fig_scores.py       # Figure 3: selection scores, 2 x 2 (fig_scores.png); writes fig_scores_points.csv
python paper/figure_scripts/fig4.py             # Figure 4: batch against biology (fig4.png); writes fig4_points.csv
python paper/figure_scripts/fig5_strong.py      # Figure 5: strong settings (fig5_strong.png); writes fig5_strong_points.csv
python paper/figure_scripts/fig2.py             # supplement figure: ranks at b* (figures/fig2.png)
python paper/tools/biology_check_table.py       # also writes res5_biology_tuned.json (tools at their best 10-dimension setting)
(cd paper/figures && sha256sum fig*.png fig*.pdf fig1.svg > MANIFEST.sha256)
