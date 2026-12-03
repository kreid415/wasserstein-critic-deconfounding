# Inputs of Figures 2-4, Table 1 and Supplementary Figures S7-S9 (Pass 27 numbering: the collapse rate is Table 1 and the placement figure is Figure 4; copied unchanged; the figure scripts read nothing else; Figure 1 is the model schematic and reads no data; Supplementary Figure S9, the former Figure 1b, reads only paper_numbers.json and curves.csv)

| File | Source |
|---|---|
| paper_numbers.json | `paper_numbers.json` of the sweep analysis in the workstation directory /home/kendall/experiment_data/wasserstein-critic-deconfounding/sweep_analysis_final_20261112 (run of 2026-11-11); analysis commit 3280bd41be1628f67679b97d0011739f480c7378 on sweep-paper, whose analysis code equals that of 8595a16, `_meta.git_dirty` false |
| curves.csv, baseline_points.csv, transfer_strength.csv, single_methods.csv | `tables/` of the same directory |

Since Pass 35 (2026-11-12) these copies are made by `figure_scripts/copy_sweep_tables.py` (the sweep folder is its constant `SWEEP`), which checks each source file against the SHA-256 in the source folder's own MANIFEST.sha256 before copying and then writes the copy's line in this folder's MANIFEST.sha256. Before Pass 35 they were copied by hand from the run of 2026-11-05 (sweep_analysis_final_20261105; `paper_numbers.json` through Claude Science artifact 52c258c0-4e2f-4eae-b277-36d219820e7d, version v1b0c059e). The two runs use the same analysis code and differ by one baseline fit: Scanorama with 80 neighbours on atac_large, fitted on 2026-11-11 with Scanorama's embedding-only call (`scanorama.integrate_scanpy`; fit code commit 65c9beb on branch scanorama-l80-rerun, scorer commit 10a1ca5; record /home/kendall/experiment_data/wasserstein-critic-deconfounding/scanorama_l80_rerun_20261112/RUN_RECORD.md). Baselines are all 448 planned rows. Of the tables copied here, `baseline_points.csv`, `transfer_strength.csv` and `paper_numbers.json` changed; the others are byte-identical in both runs.
Since Pass 23 no figure or table reads `best_of_k.csv`, `best_of_k_real_mean.csv` or `placement_summary.csv`: the best-of-k analysis (the expected best selection score among k settings, k = 1 to 6) was removed from the paper (`paper/pass23_changelog.md`, Removed claims), and with it the former Figure 6a, Supplementary Figure S6 (best of k per task) and panel b of Supplementary Table S7. The files stay here as the record of that removed analysis, with their checksums in MANIFEST.sha256. They are from the run of 2026-11-05 (`tables/` of sweep_analysis_final_20261105, and `placement_summary.csv` as described below) and were not updated in Pass 35; `copy_sweep_tables.py` copies them from there.
SHA-256 of every file: MANIFEST.sha256 (`sha256sum -c MANIFEST.sha256`).


## Added for Supplementary Tables S6-S7 and Figures S1-S6 (branch supp-items; `figure_scripts/make_supp_figures.sh` rebuilds everything)

Copied unchanged from `tables/` of the sweep analysis directory D/sweep_analysis_final_20261112 (same run as above; byte-identical to the copies of the run of 2026-11-05; `figure_scripts/copy_sweep_tables.py`, which `figure_scripts/copy_supp_inputs.sh` runs; SHA-256 in MANIFEST.sha256):
`ranking_pairs.csv`, `low_signal_pairs.csv` (Table S6, Figures S1, S2, S5), `best_of_k.csv` (read by no figure or table since Pass 23), `label_transfer_nearest_any_crossing.csv` (the sweep analysis's `label_transfer.csv`, kept for the record; since 2026-11-09 `label_transfer.csv` is rebuilt from it, see below), `label_transfer_curve.csv` (Figure S3), `secondary.csv` (Supplementary Table S8; added on branch supp-analysis), and
`placement_summary.csv`, the output of `experiments/sweep_checks/check_sweep_placement.py` (branch sweep-paper, commit 3280bd4; the output file itself is not tracked in that repository), copied from `experiments/sweep_checks/out/` of the worktree wt_sweep_paper; its SHA-256 equals that of Claude Science artifact version 13ab3936 (read by no table since Pass 23: it fed panel b of Supplementary Table S7, removed with the best-of-k analysis).

Derived (scripts record the inputs; SHA-256 in MANIFEST.sha256):
| File | Made by | From |
|---|---|---|
| `sensitivity_ranks.csv` | `figure_scripts/prep_supp_figure_data.py --only sensitivity` | `analysis_sweep.json` (sha256 94beec5938bb...; 197104bb7ebb... in the run of 2026-11-05, which gave the same file) of the sweep analysis, `sensitivity` block |
| `metric_scores.csv` | `prep_supp_figure_data.py --only metrics` | the 3,481 score files listed in `inputs/scores_list.txt` (sha256 81364d72f35f...; 3,480 files before Pass 35 added the Scanorama fit), joined to `inputs/manifest.tsv`; columns are the individual scIB metrics and the sha256 of the latent each row was scored from |
| `label_transfer_types.csv` | `figure_scripts/prep_label_transfer_types.py` (scvi-api environment) | the saved latents of the 120 first-crossing label-transfer rows (checked against the latent sha256 of each score row); the macro F1 recomputed from the per-type values equals the rebuilt `label_transfer.csv` for all 120 rows (1e-9). Figure S3 was redrawn from this copy in Pass 24 Part b |
| `figS3_values.csv` | `figure_scripts/figS3.py` (Pass 25; written on every run, byte for byte the same) | `label_transfer_types.csv`, `label_transfer.csv`, `low_signal_pairs.csv`; the values Figure S3 draws, for the six real tasks only: one row per decoder (`cond`), task, method (`arm`, plain scVI excluded) and cell type, plus one row per decoder, task and method with `celltype` "macro F1"; columns `f1`, `f1_plain` (plain scVI's F1, same decoder, task and cell type) and `diff` = `f1` - `f1_plain`. Since Pass 37 Figure S3 draws only the per-type rows; the "macro F1" rows are the values of Figure 5a, which `fig_downstream.py` checks against this file |
| `fig_scores_points.csv` | `figure_scripts/fig_scores.py` (Pass 39; Pass 42 redraft; written on every run, byte for byte the same) | SUPERSEDED in the to-do pass (last section: Figure 6 now draws eight tasks, the script reads `metric_scores.csv` and the columns are `decoder`, `method`, `task`, `d`); this row describes the Pass 42 version: `transfer_strength.csv`, `single_methods.csv`; every value main Figure 3 draws: columns `panel` (a: batch-conditioned decoder and the tools, b: unconditioned decoder), `decoder`, `method` (`conditioned scVI`, `unconditioned scVI`, `JS discriminator`, ...), `setting`, `task` (six real tasks), `S` (selection score, 0.4 x batch + 0.6 x biology, at the tuned strength or setting, or the fixed setting for conditioned and unconditioned scVI, the scvi-tools adversary and PCA) and `S_minus_conditioned_scvi` (`S` minus batch-conditioned scVI's `S` on the same task). Test: `paper/tools/test_fig_scores.py` |
| `fig2_tuned_points.csv` | `figure_scripts/fig2_methods.py` (Pass 42; written on every run, byte for byte the same) | `curves.csv`, `transfer_strength.csv`; the curves main Figure 2 draws (ATAC small, batch-conditioned decoder, six penalties; `lam` 0 = conditioned scVI): columns `arm`, `lam`, `batch`, `biology`, `selection` (0.4 x batch + 0.6 x biology). Test: `paper/tools/test_fig2_fig5.py` |
| `table1_tuned.csv` | `figure_scripts/fig2_methods.py` (Pass 42; written on every run, byte for byte the same) | `curves.csv`, `transfer_strength.csv`; the tuned readings on ATAC small (conditioned scVI first, then the penalties by selection score): columns `method`, `penalty strength`, `batch`, `biology`, `selection score`. Test: `paper/tools/test_fig2_fig5.py` |
| `fig5_strong_points.csv` | `figure_scripts/fig5_strong.py` (Pass 42; written on every run, byte for byte the same) | `curves.csv`; every value main Figure 5 draws (batch-conditioned decoder, since the to-do pass all eight tasks; rows with `n_fail` > 0 are used): columns `panel` (a: highest batch score reached minus conditioned scVI's; b: biology kept at the shared strong level minus conditioned scVI's, for pooled critic, reference critic and JS discriminator), `task`, `arm`, `level` (panel b: the highest batch score all three reach), `value`. Test: `paper/tools/test_fig2_fig5.py` |
| `figS9_points.csv` | `figure_scripts/figS9.py` (Pass 26; written on every run, the same values each time; it was `fig1b_points.csv`, written by `fig1.py`, before Figure 1b moved to Supplementary Figure S9) | `curves.csv`, `paper_numbers.json`; the rows Supplementary Figure S9 draws: ATAC small, unconditioned decoder, the discriminator, reference critic and MMD, with plain scVI as `lam` 0 for each arm; columns `arm`, `lam` (penalty strength), `batch` (batch score), `biology` (biology score); sorted by arm, then `lam` |
| `figS9_reading.csv` | `figure_scripts/figS9.py` (Pass 26; same run; it was `fig1b_reading.csv`) | one row per arm: `strength` where the batch-score curve first reaches b*, interpolated on the log scale between the two bracketing strengths `lam_below` and `lam_above` with the same fraction t as the biology reading; `batch` (= b*); `biology` (the reading at b*, equal to `bio_at_bstar` in `paper_numbers.json` to 1e-9, which figS9.py asserts) |
| `scaling_check_ranks.csv` | `figure_scripts/figS5.py` via `scaling_checks.py` | `metric_scores.csv`; the unscaled reading reproduces the 78 readings and ranks of `ranking_pairs.csv` before any variant is run |

## Label transfer at the first crossing of b* (2026-11-09; changed after the first results had been read)

The paper reads each penalty where its batch-score curve first reaches the matched batch removal b*. Label transfer had used the failure-free strength whose seed-mean batch score is nearest b* at any crossing, which for some penalties is a collapsed strength far past the first crossing. Rule, in `paper/tools/first_crossing_strength.py`: from plain scVI (strength 0) up the penalty's strengths, take the first point with batch score at least b*; of that point and the one before it choose the one nearer b* (a tie goes to the smaller strength), or the upper one when the one before is plain scVI. 31 of the 96 penalty rows changed strength.

| File | Script | From |
|---|---|---|
| first_crossing_strength.csv (in MANIFEST.sha256) | `paper/tools/first_crossing_strength.py` | curves.csv, ranking_pairs.csv, low_signal_pairs.csv |
| label_transfer.csv (in MANIFEST.sha256; same columns and row order as before) | `paper/tools/label_transfer_first_crossing.py` | penalty rows: label_transfer_curve.csv at the strengths of first_crossing_strength.csv, with n_runs and not_evaluable read from analysis_sweep.json of the sweep analysis; plain scVI and scvi_adv rows: label_transfer_nearest_any_crossing.csv |

## Direct biology check at the first crossing (Pass 24 Part b)

The paper now reads the check from these paper-branch copies only. The earlier reading is retained for the comparison in
Supplementary Note 12. No new fits or readouts were added. All copied files and the generated summary are in this directory's
`MANIFEST.sha256`; the new run's own manifest is copied unchanged and checked relative to its directory.

| File or directory | Source or generator | Use |
|---|---|---|
| `biology_check_first_crossing/tables/`, `summary.md`, `biology_check.json`, `MANIFEST.sha256` | Unchanged copies (since Pass 35 made by `figure_scripts/copy_sweep_tables.py`) from `/home/kendall/experiment_data/wasserstein-critic-deconfounding/biology_check_20261112_scanorama_l80/run/` (784 fits; the run of 2026-11-09 in `biology_check_20261109_first_crossing/run/`, 783 fits, lacked the Scanorama fit with 80 neighbours on atac_large; every other table is byte-identical), code commit `8073db6`; the record identifies the strengths file by SHA-256 | Table S10, Res-5, Supplementary Note 12 |
| `biology_check_nearest_any_crossing/tables/summary_by_method.csv`, `summary.csv` | Unchanged copies from `/home/kendall/experiment_data/wasserstein-critic-deconfounding/code/wt_biology_check/docs/biology_check/tables/` | Earlier reading, retained for Note 12 and retired ledger rows |
| `res5_biology.json` | `python paper/tools/biology_check_table.py`, from the new run's summary tables and lung per-type table; checks the strengths-file hash and each selected strength. Harmony, Scanorama and sysVI are read on each real task at their placement setting (the `lam` of `transfer_strength.csv`, the same for both decoders, with 10 dimensions), and PCA at `lam=0,dim=10`; the earlier means over every scored setting come from `summarize(tool_settings="all")` | Table S10 summary arithmetic, rare-type counts and ionocyte detail |
| `res5_biology_all_settings.json` | What `summarize(tool_settings="all")` returns (Harmony, Scanorama, sysVI and PCA as means over every scored setting); `python paper/tools/biology_check_table.py` writes it too. Until Pass 35 it was the `res5_biology.json` of Pass 24 unchanged; that file is kept in `before_scanorama_l80/` | The earlier means named in Supplementary Note 12 |
| `res5_label_transfer.json`, `res5_label_transfer_nearest_any_crossing.json` | `paper/tools/res5_label_transfer.py`, on the rebuilt and earlier label-transfer tables respectively | Current and earlier label-transfer summaries, compared in Note 12 |

To reproduce Table S10, run `python paper/tools/biology_check_table.py`, then run `paper/tools/pass24_edits.py` on its fixed
24f2665 starting text. The edit script uses `biology_check_table.table_lines` and writes tracked P24 changes in `outline.tex`.
Then run `paper/tools/pass31_edits.py` on its fixed 0371830 starting text: it replaces the six baseline rows by the placement
reading (tracked P31 changes in `outline.tex`, plain text in `paper/supp/tableS10.tex`).
Table S11 is generated by `python paper/tools/make_supp_supp-analysis.py`; Figure S3 by `python paper/figure_scripts/figS3.py`.

## Derived in Pass 23 (written by scripts in `paper/tools/`, not copies; not in MANIFEST.sha256)

| File | Script | Used by |
|---|---|---|
| pareto_frontier.csv, pareto_frontier_median.csv, pareto_frontier.json | pareto_frontier.py (from curves.csv, paper_numbers.json, secondary.csv; checks that the uncapped hypervolume reproduces secondary.csv) | Figure 3, Supplementary Figure S8, Supplementary Table S8 (HV, HV_all), Res-3b, Supplementary Note 7 |
| collapse_common_range.csv, collapse_common_range.json | collapse_common_range.py (from metric_scores.csv, curves.csv, paper_numbers.json, secondary.csv, ranking_pairs.csv; checks that the per-fit rebuild reproduces the collapse counts of secondary.csv) | Table 1 (Figure 4 before Pass 27), Supplementary Table S8 (Coll. common), Res-4, abstract, Supplementary Note 7 |
| table1_collapse.csv | make_table1.py (Pass 27; from collapse_common_range.csv; also writes `paper/table1.tex`); columns `cond` (1 batch-conditioned, 0 unconditioned decoder), `arm`, `task`, `k` and `n` (collapsed fits and fits counted, empty in the `median` rows), `rate_pct` (100 times `rate_common`; the median over the six real tasks in the `median` rows) | Table 1 |
| res2_seed_noise.json | res2_seed_noise.py | Res-2 |
| res5_label_transfer.json | res5_label_transfer.py (from label_transfer.csv, ranking_pairs.csv) | Res-5 |
| replication_mean_ranks.json | replication_mean_ranks.py | Supplementary Note 13, Res-2b |
| res3_curve_numbers.json | res3_curve_numbers.py | Res-3 |

## `before_scanorama_l80/`: the copies as they were before the Scanorama fit was added (Pass 35, 2026-11-12)

Pass 35 updated the copies in this folder in place from the runs of 2026-11-11 (sweep analysis and biology check with the
Scanorama fit with 80 neighbours on atac_large; `paper/pass35_changelog.md`). Where an existing test or ledger row pins a value
that changed, the earlier file is kept in `before_scanorama_l80/` under the same relative path, byte-identical to the file at
commit 6c18b74 (the last commit before Pass 35), and the test or row reads it there. Nothing in the paper reads this folder.

| File | Read by |
|---|---|
| `transfer_strength.csv` | ledger row P31_26; the tests of Passes 24 and 31 that re-run their scripts on the earlier data |
| `biology_check_first_crossing/tables/summary.csv`, `summary_by_method.csv` | ledger rows P24B0286 and P31_34; the same tests |
| `res5_biology.json`, `res5_biology_all_settings.json` | ledger rows P31_12, P31_15, P31_16 and P31_38; `test_pass31_edits.py` (the Pass 24 summary) |
| `supp_methods/baseline_coverage.csv`, `supp_methods/manifest.tsv` | ledger rows SM8_43, SM8_44, P30-0158 and P30-0159 (447 baseline fits) |
| `README.md` (this file before Pass 35) | ledger rows P23B16, SA7_38 and P30-0297 (the sentence on the fit that could not be made then) |

The tests read the earlier data through the fixture `figure_data_before_l80` of `paper/tools/conftest.py`: a temporary copy of this
folder with the files of `before_scanorama_l80/` put in place of the current ones. SHA-256 of every kept file: MANIFEST.sha256.

## Replication and simulated tasks at fitted strengths

| File | Generator in `paper/tools/` | Contents |
|---|---|---|
| `replication_metric_scores.csv` | `replication_scores_extract.py` | Individual metrics, fit identifiers, and latent and score file hashes from the X1 score files listed at commit `a475ea3`. |
| `replication_scvi.csv` | `replication_tuned.py` | Mean batch, biology and selection scores on sweep and new seeds for scVI with each decoder. |
| `replication_cells.csv` | `replication_tuned.py` | Scores at every replicated penalty strength, gains over scVI on the same seeds, and whether the full sweep selected that strength. |
| `replication_readings.csv` | `replication_tuned.py` | Replicated strengths and the scores and ranks at the one with the highest sweep score. |
| `replication_pairs.csv` | `replication_tuned.py` | Kendall rank correlations, highest-scoring penalties, and scVI scores by task and decoder. |
| `replication_headroom.csv` | `replication_tuned.py` | Smallest of the six penalties’ best batch scores, its difference from scVI, and whether penalties were replicated. |
| `replication_numbers.json` | `replication_tuned.py` | Fit counts, score and rank comparisons, and exact sign-flip tests grouped by decoder–task pair, task or task family. |
| `simulation_tuned.csv` | `make_supp_tables.py` | Tuned or fixed settings, batch and biology scores, mean selection scores, standard deviations and gains over scVI for the simulated tasks in Table S12. |


## Count-only refit (2026-11-26; branch refit-refresh)

`paper/figure_data/` (default) now holds the tables of the count-only refit with rule (a): the four RNA tasks (pancreas, lung, immune,
human-mouse immune) refitted on count-only cells replace their original rows; the ATAC tasks and the simulated tasks keep their original
fits. Biology score = mean of the metrics that exist (lung averages 5, because its two isolated-label metrics are undefined in the
count-only data). `paper/figure_data_ruleb/` holds the same for rule (b): the two isolated-label metrics are dropped for every task
(this also changes the ATAC tasks). The original run (D/sweep_analysis_final_20261112) is the reference: its tables are in git history
(commit d202ca2) and are rebuilt by `copy_sweep_tables.py --refit-sweep D/sweep_analysis_final_20261112 --data <folder>`.

| Folder | Source (D = /home/kendall/experiment_data/wasserstein-critic-deconfounding) |
|---|---|
| figure_data | D/sweep_analysis_countrefit_a_20261126 (WCD_BIO_RULE=available; code commit 5e8b19f of branch count-refit-analysis) |
| figure_data_ruleb | D/sweep_analysis_countrefit_b_20261126 (WCD_BIO_RULE=no_isolated; same commit) |

Re-run (repository root, workstation, python with pandas, matplotlib, scipy):
```
python paper/figure_scripts/copy_sweep_tables.py --refit-sweep $D/sweep_analysis_countrefit_a_20261126 --data paper/figure_data
python paper/figure_scripts/copy_sweep_tables.py --refit-sweep $D/sweep_analysis_countrefit_b_20261126 --data paper/figure_data_ruleb
python paper/figure_scripts/prep_supp_figure_data.py --sweep $D/sweep_analysis_countrefit_a_20261126 --only metrics    # metric_scores.csv (same files for both rules)
python paper/figure_scripts/refit_mockups.py <original data folder> paper/figure_data paper/figure_data_ruleb <out>  # four figures + table1_tuned.csv per run
python paper/tools/seed_noise_tuned.py paper/figure_data paper/figure_data available ; ... paper/figure_data_ruleb no_isolated   # likewise rescaled_score_check.py
python paper/tools/fig5_reach_check.py paper/figure_data   # and paper/figure_data_ruleb
python paper/tools/refit_compare.py <orig> paper/figure_data paper/figure_data_ruleb paper/refit_refresh ; python paper/tools/claims_compare.py <orig> paper/figure_data paper/figure_data_ruleb paper/refit_refresh
```
The b*-based derived tables (collapse_common_range, first_crossing_strength, label_transfer, res2, res3, res5_label_transfer,
placement_components, sensitivity_ranks) were rebuilt from rule (a) only. Files that could not be refreshed, and why, are in
`REFIT_STATUS.csv`; the main text of the redraft does not read the b*-based files. `paper/figures/` is NOT rebuilt on this branch: the
mock-ups are written by `refit_mockups.py` to a folder of your choice (the committed copies are in `paper/refit_refresh/mockups/`).


## Count-only refit (2026-11-26; branch refit-refresh)

`paper/figure_data/` (default) now holds the tables of the count-only refit with rule (a): the four RNA tasks (pancreas, lung, immune,
human-mouse immune) refitted on count-only cells replace their original rows; the ATAC tasks and the simulated tasks keep their original
fits. Biology score = mean of the metrics that exist (lung averages 5, because its two isolated-label metrics are undefined in the
count-only data). `paper/figure_data_ruleb/` holds the same for rule (b): the two isolated-label metrics are dropped for every task
(this also changes the ATAC tasks). The original run (D/sweep_analysis_final_20261112) is the reference: its tables are in git history
(commit d202ca2) and are rebuilt by `copy_sweep_tables.py --refit-sweep D/sweep_analysis_final_20261112 --data <folder>`.

| Folder | Source (D = /home/kendall/experiment_data/wasserstein-critic-deconfounding) |
|---|---|
| figure_data | D/sweep_analysis_countrefit_a_20261126 (WCD_BIO_RULE=available; code commit 5e8b19f of branch count-refit-analysis) |
| figure_data_ruleb | D/sweep_analysis_countrefit_b_20261126 (WCD_BIO_RULE=no_isolated; same commit) |

Re-run (repository root, workstation, python with pandas, matplotlib, scipy):
```
python paper/figure_scripts/copy_sweep_tables.py --refit-sweep $D/sweep_analysis_countrefit_a_20261126 --data paper/figure_data
python paper/figure_scripts/copy_sweep_tables.py --refit-sweep $D/sweep_analysis_countrefit_b_20261126 --data paper/figure_data_ruleb
python paper/figure_scripts/prep_supp_figure_data.py --sweep $D/sweep_analysis_countrefit_a_20261126 --only metrics    # metric_scores.csv (same files for both rules)
python paper/figure_scripts/refit_mockups.py <original data folder> paper/figure_data paper/figure_data_ruleb <out>  # four figures + table1_tuned.csv per run
python paper/tools/seed_noise_tuned.py paper/figure_data paper/figure_data available ; ... paper/figure_data_ruleb no_isolated   # likewise rescaled_score_check.py
python paper/tools/fig5_reach_check.py paper/figure_data   # and paper/figure_data_ruleb
python paper/tools/refit_compare.py <orig> paper/figure_data paper/figure_data_ruleb paper/refit_refresh ; python paper/tools/claims_compare.py <orig> paper/figure_data paper/figure_data_ruleb paper/refit_refresh
```
The b*-based derived tables (collapse_common_range, first_crossing_strength, label_transfer, res2, res3, res5_label_transfer,
placement_components, sensitivity_ranks) were rebuilt from rule (a) only. Files that could not be refreshed, and why, are in
`REFIT_STATUS.csv`; the main text of the redraft does not read the b*-based files. `paper/figures/` is NOT rebuilt on this branch: the
mock-ups are written by `refit_mockups.py` to a folder of your choice (the committed copies are in `paper/refit_refresh/mockups/`).

## To-do pass, data inputs (2026-12-02; branch todo-pass)

Every analysis covers all eight tasks; the five degenerate embeddings (fewer distinct latent rows than 1% of cells; Supplementary
Note 3; listed in `degenerate_embeddings.csv`, all Sinkhorn with the conditioned decoder on sim2) are excluded, and seed means use
the remaining seeds. The sweep analysis was rerun with them excluded (analysis code: branch todo-pass-sweep, commit 06c10c8,
`experiments/todo_degenerate_exclusion/run_one.sh`; runs D/sweep_analysis_todo_a_20261202 (main biology score) and
D/sweep_analysis_todo_b_20261202 (isolated-label metrics omitted)).

| File | Written by |
|---|---|
| metric_scores.csv (3,476 fits used) | `python paper/figure_scripts/prep_supp_figure_data.py --sweep $D/sweep_analysis_todo_a_20261202 --only metrics` |
| degenerate_embeddings.csv | copy of $D/sweep_analysis_todo_a_20261202/inputs/failures.csv (status degenerate) |
| fit_times.csv (wall-clock fit time of the 3,476 fits used, from each latent file's fit record) | `python paper/tools/fit_times_extract.py $D/sweep_analysis_todo_a_20261202/inputs/latents.tsv $D/sweep_analysis_todo_a_20261202/inputs/manifest.tsv paper/figure_data/fit_times.csv` |

## To-do pass (eight tasks, degenerate embeddings excluded)

All counts, medians and figures below cover the eight tasks (the six non-simulated tasks plus sim1 and sim2) with the five degenerate
embeddings excluded. `figure_data_ruleb` is the same analysis with the two isolated-label metrics omitted from the biology score
on every task (rule `no_isolated`; tuning is redone on that score). Selection score S = 0.4 x batch score + 0.6 x biology score
(no rescaling); the tuned strength of a penalty is the strength > 0 with the highest seed-mean S on a task and decoder; all of this
logic is in `paper/tools/todo_selection.py`, which every script below imports. Run from the repository root with a python that has
pandas, numpy, scipy and matplotlib (`ENVIRONMENT_paper_tools.explicit.txt`, `figure_scripts/ENVIRONMENT.txt`); no random numbers are
used except the fixed seeds of the Figure 1 schematic (`RNG_SEED`) and the Figure 5 jitter (`default_rng(0)`).

Inputs (copied, not written by these scripts): `metric_scores.csv`, `degenerate_embeddings.csv`, `fit_times.csv` (above), and the sweep
tables `curves.csv` of both folders (only Figure 5 and its checks read them; `n_fail` > 0 rows are seed means of the remaining
seeds and are used). Rerun, in this order, after any of these inputs changes:

```
D=/home/kendall/experiment_data/wasserstein-critic-deconfounding
python paper/tools/reference_batch_coverage.py --run $D/sweep_analysis_todo_a_20261202            # 1
python paper/tools/todo_numbers.py                                                                # 2
bash paper/figure_scripts/make_figures.sh                                                         # 3
python -m pytest -q paper/tools                                                                   # 4
```

| Step | Writes | Reads |
|---|---|---|
| 1 `reference_batch_coverage.py [--run DIR]` | `reference_batch_coverage.csv` (task, n_cells, n_batches, n_types, reference, ref_types, missing_types) and `reference_batch_coverage.json` (the run folder and the sha256 of its `inputs/latents.tsv`) | one latent file per task: the conditioned-scVI fit (arm none, cond 1, seed 100) listed in `inputs/latents.tsv` and `inputs/manifest.tsv` of the run; stops unless the reference batch is the batch with the highest cell-type entropy (ties: the larger batch). The committed csv was written from the 8-fit subset `brief/run_subset` of the real run (`--run` of that folder); rerun it on the real run folder and compare. |
| 2 `todo_numbers.py` (no arguments) | in both `figure_data/` and `figure_data_ruleb/`: `tuned_gain_seed_noise.csv` and `tuned_pairwise_penalty_gaps.csv` (`seed_noise_tuned.py`), `rescaled_score_check.csv` and `rescaled_score_check_summary.csv` (`rescaled_score_check.py`), `fig5_reach_check.csv` (`fig5_reach_check.py`), `fig_scores_points.csv`, `fig4_points.csv`, `fig5_strong_points.csv` (the values of Figures 6, 4 and 5; the figure scripts write the same bytes), `strong_seed_omitted.csv` (the Figure 5 reading repeated with every fit of one seed omitted: `omitted_seed, task, arm, lam_all_seeds, lam_seed_omitted, value, least_loss`, 72 rows); in `figure_data/` only: `training_time.csv` (`method, task, n_fits, median_seconds, ratio`), `training_time_table.csv` (median minutes to 1 decimal and ratio to 2 decimals per task); and `paper/todo_numbers.csv` (`name, value, source, selector`: 694 required names, `value` unrounded, `source` the file it is computed from) | `metric_scores.csv`, `fit_times.csv`, `degenerate_embeddings.csv`, `reference_batch_coverage.csv`, `curves.csv`; the required names are in `paper/tools/todo_required_names.txt`. Stops if the strong-penalty costs read from `curves.csv` differ from those of the fits by more than 1e-9. Scope prefixes of the names: none = eight tasks, `six.` = the six non-simulated tasks (reproduces the numbers of the paper, e.g. 35 of 36 tuned gains above conditioned scVI), `isolated_omitted.` = eight tasks, rule `no_isolated`. |
| 3 `make_figures.sh` | `paper/figures/fig1.{png,pdf,svg}` (the approved option B), `fig2_methods`, `fig_scores.{png,pdf}` (Figure 6: eight panels, paired decoders), `fig4.{png,pdf}` (Figure 4: a batch against biology, b training time), `fig5_strong.{png,pdf}`, `figS_value_grids.{png,pdf}` (new supplementary figure), `fig2`, and `figures/MANIFEST.sha256`; the points files above | `metric_scores.csv` (Figures 4 and 6), `training_time.csv` (Figure 4b), `curves.csv` (Figure 5), `fig4_points.csv` (the supplementary figure) |

Notes. (i) After a new `curves.csv` and a rerun of steps 2 and 3, the derived lines of `figure_data/MANIFEST.sha256` and
`figure_data_ruleb/MANIFEST.sha256` (`fig*_points.csv`, `fig5_reach_check.csv`, `tuned_*.csv`, `strong_seed_omitted.csv`, ...) must be refreshed with the new hashes;
`make_figures.sh` checks `figure_data/MANIFEST.sha256` first. (ii) The rerun tables replace `curves.csv` rows of sim2 Sinkhorn: the
four ledger rows `strong.median_max_batch_gain.sinkhorn`, `strong.n_weak_reaching_level` and their `isolated_omitted.` twins change
(computed from the fits, they become 0.03935087747884558 and 1; every other row is computed from `metric_scores.csv` and does not change).
(iii) `make_figures.sh` no longer runs `paper/tools/biology_check_table.py`: it stops on its own check that the direct biology check was
made at the strengths of `first_crossing_strength.csv`, which was not rerun after the count-only refit (`REFIT_STATUS.csv`); no figure reads
its output. (iv) Training time: median `fit_seconds` of the fits used, per method and task (penalties and conditioned scVI on their
conditioned-decoder fits, all strengths and seeds; the scvi-tools adversary, sysVI and scANVI on all their fits), ratio to conditioned scVI on
the same task; all fits of one task ran on one GPU model (SI-17), so ratios compare like with like.

## To-do pass, sweep tables (2026-12-02; branch todo-pass)

| File | Written by |
|---|---|
| curves, baseline_points, transfer_strength, single_methods, ranking_pairs, low_signal_pairs, label_transfer_curve, secondary, best_of_k(_real_mean), label_transfer_nearest_any_crossing, paper_numbers.json | `python paper/figure_scripts/copy_sweep_tables.py --refit-sweep $D/sweep_analysis_todo_a_20261202 --data paper/figure_data` (and `$D/sweep_analysis_todo_b_20261202 --data paper/figure_data_ruleb`) |
| sensitivity_ranks.csv | `python paper/figure_scripts/prep_supp_figure_data.py --sweep $D/sweep_analysis_todo_a_20261202 --only sensitivity` |
