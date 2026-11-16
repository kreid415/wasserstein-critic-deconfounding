#!/usr/bin/env bash
# Rebuild fig1-fig4 and fig_downstream (PNG 300 dpi + PDF in paper/figures/; Figure 1 also SVG) from paper/figure_data/. Run from the repository root.
# Pass 37: manuscript numbers are in paper/REPRODUCE.md 5.6; fig_downstream is Figure 5 and fig4 (placement) Figure 6.
# Pass 27: the collapse-rate figure (former Figure 4) is Table 1, paper/tools/make_table1.py; the placement figure (former Figure 5) is Figure 4.
# Pass 40: main Figures 2 and 3 are figS9.py and figS7.py (also run by make_supp_figures.sh); the figures use the tuned strength.
# Environment: Python, matplotlib, pandas, numpy (versions in figure_scripts/ENVIRONMENT.txt). The only random numbers are the
# fixed-seed point clouds of the Figure 1 schematic (RNG_SEED in fig1.py).
set -euo pipefail
cd "$(dirname "$0")/../.."
(cd paper/figure_data && sha256sum -c MANIFEST.sha256)
for n in 1 2 3 4; do python paper/figure_scripts/fig$n.py; done
python paper/figure_scripts/figS9.py            # main Figure 2, matched batch removal on ATAC small, batch-conditioned (Pass 40)
python paper/figure_scripts/figS7.py            # main Figure 3, biology at b* with leave-one-seed-out bars (Pass 40)
python paper/figure_scripts/fig_scores.py       # Pass 39: Figure 6, selection score per method and real task (reads transfer_strength.csv, single_methods.csv)
python paper/tools/biology_check_table.py       # Pass 40: also writes res5_biology_tuned.json (tools at their best 10-dimension setting)
python paper/figure_scripts/fig_downstream.py   # Pass 37: Figure 5, downstream biology (reads figS3_values.csv, written by figS3.py, and checks it)
(cd paper/figures && sha256sum fig*.png fig*.pdf fig1.svg > MANIFEST.sha256)
