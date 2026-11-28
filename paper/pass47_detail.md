# Pass 47 manuscript detail

Base commit `5cbc263` on `pass47-pilot-degenerate`. The Methods addition is one sentence. The supplement contains one new paragraph in Note 2, two sentences in Note 3 and one sentence in Note 9. The Pass 47 entry is at the top of [CHANGES.md](manuscript/CHANGES.md).

## Exact additions to the paper

### A. Supplementary Note 2, after the two input pilots

```tex
A further pilot repeated 132 pancreas and immune fits to check the strong-settings result for maximum mean discrepancy (MMD) and Sinkhorn.
We kept the original as-distributed files, batch-conditioned decoder, strengths and seeds (100--102).
Before each penalty, we standardised latent dimensions using their minibatch means and standard deviations.
Figure~5a gives each penalty's highest batch score across fitted strengths minus that of conditioned scVI (single-cell variational inference).
Across six real tasks, medians changed from 0.039 to 0.041 (MMD) and from 0.037 to 0.034 (Sinkhorn).
The six penalties kept their order, so count-only refits omitted standardisation.
Sinkhorn collapsed in 18 of 36 pancreas and 20 of 36 immune refits, against 7 and 8 without standardisation.
Standardised MMD had 0 collapses in 30 fits per task.
In 8 pancreas Sinkhorn fits (strengths 3,000 to 30,000), all 16,382 cells occupied 1 to 6 distinct latent points.
Standardisation undoes shrinkage, so lowering the penalty requires making all cells coincide, where it vanishes.
One fit had an undefined cell-cycle score.
In the others, single-cell integration benchmark (scIB) scores reflect tie-breaking among identical points.
We count these fits as collapsed and do not interpret their scores.
```

### B. Supplementary Note 3, after the score definitions

```tex
We checked all 3,481 analysed latents for degenerate embeddings (fewer distinct latent points than 1\% of cells in the embedding) and found five overall, with zero among the 1,745 count-only refit latents.
These collapsed fits all came from batch-conditioned Sinkhorn on simulation 2 (4 to 20 distinct points for 19,318 cells at strengths from 1,000 to 30,000) and contributed to neither the tuned-strength results (tuned strength 0.1) nor the strong-settings analysis (real tasks only).
```

### C. Methods, end of the score-definition paragraph

```tex
We checked every latent for a degenerate embedding and describe the five we found in Supplementary Note~3.
```

### D. Supplementary Note 9, after the input-pilot counts

```tex
A later standardised-latent pilot added 132 fits (Supplementary Note~2).
```

## E. Number ledger

[pass47_numbers.csv](pass47_numbers.csv) contains all 176 rows in the Pass 46 column order. Its entry at the end of `LEDGERS` is the only edit to [check_ledger.py](tools/check_ledger.py). Figure, note and table identifiers are document references. The rows below cover the scientific quantities, including numbers written as words, repeated quantities and inputs to calculated values.

| Row IDs | Location | Quantities checked |
| --- | --- | --- |
| P47_001–P47_004 | Note 2 | Pilot fit count, both seed endpoints and the number of real tasks |
| P47_005–P47_009 | Note 2 | Original and standardised medians for each penalty refitted, and number of penalties in the comparison |
| P47_010–P47_019 | Note 2 | Sinkhorn collapses and matched denominators on each task, and both MMD collapse counts and denominators |
| P47_020–P47_025 | Note 2 | Degenerate pancreas pilot fits, both strength endpoints, cells and distinct-point range |
| P47_026–P47_027 | Note 2 | Separate score-file count and the one held-out fit included as scored |
| P47_028–P47_032 | Note 3 | Total latents, strict percentage threshold, degenerate count and both count-only refit counts |
| P47_033–P47_040 | Note 3 | Simulation identifier, distinct-point range, cells, strength range and tuned strength |
| P47_041 | Methods | Degenerate embeddings |
| P47_042 | Note 9 | Later pilot fits |
| P47_043–P47_050 | Table S13 | RNA task count and pancreas row |
| P47_051–P47_057 | Table S13 | Lung row |
| P47_058–P47_064 | Table S13 | Immune row |
| P47_065–P47_071 | Table S13 | Human–mouse immune row |
| P47_072–P47_073 | Table S13 footnote | Available lung biology metrics and undefined isolated-label metrics |
| P47_074–P47_108 | Table S14 | All seven small ATAC rows, five numeric columns each |
| P47_109–P47_143 | Table S14 | All seven large ATAC rows, five numeric columns each |
| P47_144 | Table S14 footnote | Seeds per setting |
| P47_145–P47_169 | Note 12 | ATAC tasks and one tested strength on either side of each tuned strength for every penalty and task |
| P47_170–P47_171 | Note 12 | Seeds per penalty strength and total peak-matrix fits |
| P47_172–P47_176 | Note 12 | Selection-score comparisons on each matrix, both denominators and batch-score comparisons |

The pilot summaries use `mode == scored`. The six medians have the same order in A1 and A3Z. Applying `100 * n_distinct < n_cells` reproduced every flag in both latent-check CSV files. The fit tags identify the tasks, decoders and strength endpoints. The pilot metadata record one held-out fit with an available-metric biology score. The author's brief identifies cell-cycle conservation as the missing metric.

For Table S13, the task metadata give original cells, batches and epochs. Count-only latent records supply the retained cell counts. Retained batch counts follow the original batch metadata and the named batch removals in `scripts/prep_scib_task.py`. Refit epochs follow the cell-count rule in `scripts/build_paper_manifest.py`. For Table S14, the penalty strengths come from `best_lam` in the conditioned rows of `transfer_strength.csv`. The baseline strength and the four score columns come from the matching rows of `cp_peaks_vs_gene_activity.csv`.

The Note 12 comparisons use those underlying scores at full precision. The two matrix-specific counts compare each penalty's selection score with conditioned scVI on the same task. The batch-score count compares the two matrices for each Table S14 row. The tested strengths immediately below and above each tuned strength also matched their neighbours in `curves.csv`.

## Unresolved numbers and deviations

Every requested numerical result has a source. No printed value in the material checked disagreed with its data at the stated precision. The Note 2 paragraph is 188 words against the approximate target of 150. Note 3 uses two sentences to cover the requested definition, counts and exclusions.

For the tuned strength of 0.1, P47_039 verifies the analysed fit in `paper/data_checks/`. P47_040 additionally uses `paper/figure_data/simulation_tuned.csv` because the latent-check files record which strengths were fitted but do not identify the tuned strength.

## F. Verification

Both commands used `/home/kendall/.claude-science/conda/envs/scvi-api/bin/python` from the repository root. The ledger command exited 0.

```text
$ python paper/tools/check_ledger.py
paper/pass47_numbers.csv: 176 values re-read, 0 pointers checked for the path only, 0 failures
retired rows: known-stale=238, not-live=93, removed=104, replaced=260
ledger check: OK
```

Pytest exited 1. A clean local clone of `5cbc263` reported `16 failed, 169 passed in 30.16s`. All failing test identifiers match the base run.

```text
$ python -m pytest -q -p no:cacheprovider paper/tools
FAILED paper/tools/test_first_crossing_strength.py::test_committed_table_is_the_rule_on_the_curves
FAILED paper/tools/test_pareto_frontier.py::test_committed_tables_and_numbers_match_the_inputs
FAILED paper/tools/test_pass23_edits.py::test_pass23_script_reproduces_the_committed_files
FAILED paper/tools/test_pass24_biology.py::test_figs3_reads_rebuilt_types_and_renders
FAILED paper/tools/test_pass24_edits.py::test_pass24_script_reproduces_the_committed_files
FAILED paper/tools/test_pass24_edits.py::test_sensitivity_table_and_label_transfer_table_without_cross_task_means
FAILED paper/tools/test_pass28_edits.py::test_fig2a_colour_is_biology_minus_the_row_median
FAILED paper/tools/test_pass31_edits.py::test_placement_reading_stops_on_inconsistent_input[decoders-AssertionError-'harmony', 'lung', \\[\\[]
FAILED paper/tools/test_pass31_edits.py::test_placement_reading_stops_on_inconsistent_input[missing-AssertionError-'harmony', 'lung', 0\\)]
FAILED paper/tools/test_pass31_edits.py::test_placement_reading_stops_on_inconsistent_input[duplicated-AssertionError-'harmony', 'lung', 2\\)]
FAILED paper/tools/test_pass31_edits.py::test_placement_reading_stops_on_inconsistent_input[purity-AssertionError-'harmony', \\['lung'\\]]
FAILED paper/tools/test_pass31_edits.py::test_placement_reading_uses_only_the_placement_rows[True]
FAILED paper/tools/test_pass31_edits.py::test_placement_reading_uses_only_the_placement_rows[False]
FAILED paper/tools/test_pass31_edits.py::test_pass31_script_reproduces_the_committed_files
FAILED paper/tools/test_replication_tuned.py::test_regenerate_outputs_and_check_against_sweep
FAILED paper/tools/test_table1.py::test_table1_files_match_collapse_common_range
16 failed, 169 passed in 31.00s
```

The run folder `.cli-subagents/20261128T135219_1599827/` is listed in the checkout's `.git/info/exclude`. PDF compilation was left to the lead author.
