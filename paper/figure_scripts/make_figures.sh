#!/usr/bin/env bash
# Rebuild the main figures (PNG 300 dpi + PDF in paper/figures/; Figure 1 also SVG), the new supplementary figure figS_value_grids and the
# supplement figure fig2.png from paper/figure_data/. Run from the repository root.
# To-do pass (eight tasks, five degenerate embeddings excluded): Figure 1 is the approved option B, Figures 4 and 6 (fig4.py, fig_scores.py)
# read metric_scores.csv through paper/tools/todo_selection.py, Figure 4b reads training_time.csv (written by paper/tools/todo_numbers.py),
# Figure 5 reads curves.csv, figS_value_grids.py reads fig4_points.csv. Every derived table is written by the script of its figure.
# Main figures: fig1.py (schematic), fig2_methods.py (also table1_tuned.csv), fig_scores.py (Figure 6; fig_scores_points.csv), fig4.py
# (Figure 4; fig4_points.csv), fig5_strong.py (Figure 5; fig5_strong_points.csv). fig2.py (rank figure at b*) is still run because the
# supplement includes figures/fig2.png.
# Environment: Python, matplotlib, pandas, numpy (versions in figure_scripts/ENVIRONMENT.txt). The only random numbers are the
# fixed-seed point clouds of the Figure 1 schematic (RNG_SEED in fig1.py) and the fixed-seed jitter of the dots in Figure 5 (default_rng(0)).
set -euo pipefail
cd "$(dirname "$0")/../.."
(cd paper/figure_data && sha256sum -c MANIFEST.sha256)
python paper/figure_scripts/fig1.py                # Figure 1: study schematic (fig1.png, fig1.pdf, fig1.svg); reads no data
python paper/figure_scripts/fig2_methods.py        # scores against penalty strength on ATAC small; writes fig2_tuned_points.csv and table1_tuned.csv
python paper/figure_scripts/fig_scores.py          # Figure 6: selection scores per task, eight panels (fig_scores.png); writes fig_scores_points.csv
python paper/figure_scripts/fig4.py                # Figure 4: batch against biology and training time (fig4.png); writes fig4_points.csv
python paper/figure_scripts/fig5_strong.py         # Figure 5: strong settings (fig5_strong.png); writes fig5_strong_points.csv
python paper/figure_scripts/figS_value_grids.py    # supplementary figure: the values behind Figure 4a (figS_value_grids.png)
python paper/figure_scripts/fig2.py                # supplement figure: ranks at b* (figures/fig2.png)
# paper/tools/biology_check_table.py (Table S10, res5_biology*.json) is no longer run here: it stops on its own check that the direct
# biology check was made at the strengths of first_crossing_strength.csv, and that check was not rerun after the count-only refit
# (figure_data/REFIT_STATUS.csv: biology_check_first_crossing/ NOT refreshed). No figure reads its output.
(cd paper/figures && sha256sum fig*.png fig*.pdf fig1.svg > MANIFEST.sha256)
