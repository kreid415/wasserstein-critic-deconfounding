#!/usr/bin/env bash
# Rebuild Supplementary Tables S5 and S7-S12 and Supplementary Figures S1a and S1b (files figS4a, figS4b: PNG 300 dpi + PDF in paper/figures/, LaTeX in paper/supp/).
# Run from the repository root on the workstation (the figures read paper/figure_data and the sweep tables copied by step 1).
# Environment: PY = Python with matplotlib, pandas, scipy, numpy (versions in figure_scripts/ENVIRONMENT_supp.txt).
# No random numbers are used.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
$PY paper/figure_scripts/copy_sweep_tables.py                                              # 1 unchanged copies of sweep and baseline tables + sha256
$PY paper/figure_scripts/prep_supp_figure_data.py                                          # 2 sensitivity_ranks.csv, metric_scores.csv
for f in sensitivity_ranks metric_scores; do                                               # derived files: checksum recorded once
  grep -q " $f.csv$" paper/figure_data/MANIFEST.sha256 || (cd paper/figure_data && sha256sum "$f.csv" >> MANIFEST.sha256)
done
$PY paper/figure_scripts/figS4.py                                                          # Figures S1a, S1b
$PY paper/tools/rescaled_score_check.py paper/figure_data paper/figure_data                # Table S9 data (Supplementary Note 5)
grep -q " scaling_check_ranks.csv$" paper/figure_data/MANIFEST.sha256 || (cd paper/figure_data && sha256sum scaling_check_ranks.csv >> MANIFEST.sha256)
$PY paper/tools/make_supp_tables.py                                                        # 4 tables S5, S7 (tuned selection scores, checked against Figure 3 data) and S8, S12
# Compare the original replication scores with the sweep at the same fitted strengths (Tables S10 and S11).
$PY paper/tools/replication_scores_extract.py
$PY paper/tools/replication_tuned.py
(cd paper/figure_data && sha256sum -c MANIFEST.sha256)
(cd paper/figures && grep -v ' figS' MANIFEST.sha256 > MANIFEST.tmp && sha256sum figS*.png >> MANIFEST.tmp && mv MANIFEST.tmp MANIFEST.sha256)   # 5 (PNG only: the PDF files carry a creation time stamp)
