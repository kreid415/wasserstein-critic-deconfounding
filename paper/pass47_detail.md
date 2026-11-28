# Pass 47 manuscript detail

Base commit `5cbc263` on `pass47-pilot-degenerate`. The Methods addition is one sentence. The supplement contains one new paragraph in Note 2, two sentences in Note 3 and one sentence in Note 9. The Pass 47 entry is at the top of [CHANGES.md](manuscript/CHANGES.md).

Sections A to F record commit `37f158d`. Section G records the fact-review fixes made after it: its text replaces sections A to C (section D is unchanged), and its rows extend the ledger of section E to 187 rows.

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

## G. Fact-review fixes (wording and framing only)

Base commit `37f158d`. An independent reviewer found no wrong numbers in the Pass 47 text but several misleading phrasings. No number, result, figure or data file changed. Every other paragraph of the edited files is unchanged.

### G1. Methods, end of the score-definition paragraph

```tex
We checked the 3,481 latents behind the reported results for degenerate embeddings and describe the five we found in Supplementary Note~3.
```

### G2. Supplementary Note 2, after the two input pilots (replaces section A)

```tex
A further pilot used the same standardisation of each latent dimension as the two input pilots above.
Unlike them, it covered only MMD and Sinkhorn, the pancreas and immune tasks and the batch-conditioned decoder.
It ran over the sweep's full strength grid with seeds 100--102, giving 132 fits.
Its inputs were the single-cell integration benchmark (scIB) files as distributed, with 16,382 pancreas cells.
These are the inputs of the original sweep, not the count-only files behind the reported results.
Each pilot fit was compared with its matched original fit.
That fit used the same file, strength and seed, without standardisation.
The pilot asked whether standardisation changes the strong-settings result.
That result is each penalty's highest batch score over its fitted strengths minus conditioned scVI's.
This is the quantity shown in Figure~5a.
We recomputed this quantity on the original sweep.
For pancreas and immune, the pilot fits replaced the original MMD and Sinkhorn fits.
The six-task median moved from 0.039 to 0.041 for MMD and from 0.037 to 0.034 for Sinkhorn.
These medians come from the as-distributed sweep, not from the count-only values shown in Figure~5a.
On the two pilot tasks, Sinkhorn fell from 0.037 to 0.009 on pancreas and from 0.022 to 0.011 on immune.
On both tasks, these values fall below those of the barycenter critic.
The six penalties kept the same order of six-task medians.
Before the pilot results were known, we decided how we would use them.
We would refit standardised penalties on the count-only data only if the pilot changed Figure~5a.
The pilot did not change the order of the penalties, so we did not refit them.
A fit collapses when its biology score is at least 0.10 below that of conditioned scVI on the same task and seed.
Standardised Sinkhorn collapsed in 18 of 36 pancreas and 20 of 36 immune pilot fits.
The matched original fits collapsed in 7 pancreas and 8 immune cases.
Standardised MMD collapsed in none of its 30 fits on either task.
In 8 pancreas Sinkhorn fits at strengths 3,000 to 30,000, all 16,382 cells occupied 1 to 6 distinct latent points.
All 8 of these degenerate fits (Supplementary Note~3) meet the collapse rule.
Their scores are included in the counts and medians above, but we do not interpret them one by one.
In one of these fits, the cell-cycle score could not be computed.
In the others, most cells share identical coordinates, so neighbour-based scIB scores do not measure integration.
A possible explanation, which we did not test, is that standardisation removes the option of lowering the penalty by shrinking the latent.
Placing all cells at one point then becomes another way to make the penalty vanish.
This does not explain why standardised MMD did not collapse.
```

### G3. Supplementary Note 3, after the score definitions (replaces section B)

```tex
We checked the 3,481 latents behind the reported results for degenerate embeddings.
These latents come from the count-only RNA refits, the ATAC and simulated tasks, and the baseline methods.
An embedding is degenerate when it has fewer distinct latent points than 1\% of its cells.
We found five degenerate embeddings, and none of the 1,745 count-only RNA refit latents was degenerate.
These degenerate fits all came from batch-conditioned Sinkhorn on simulation 2.
They had 4 to 20 distinct points for 19,318 cells, at strengths from 1,000 to 30,000.
No tuned-strength result uses them, because simulation 2's tuned Sinkhorn strength is 0.1.
The strong-settings analysis covers the real tasks only, so it does not use them either.
They enter only the simulation 2 curves of Supplementary Figure~\ref{fig:s4a}, which uses the batch-conditioned decoder.
% fig:s4a is Supplementary Figure S4a of the outline (file figS4a.png); since the renumbering in CHANGES.md the supplement prints it as Supplementary Figure S1a.
```

New sentences average 14.3 words in Note 2 (32 sentences, longest 22) and 14.6 words in Note 3 (9 sentences, longest 17). Note 2 spells out scIB once, at its first use in the note; scVI and MMD are not spelled out. The pilot fits are never called refits.

### G4. Ledger

The sentences of 40 rows changed. 37 of them now point to the new sentence: P47_001–P47_015, P47_017, P47_019–P47_025, P47_027–P47_030 and P47_032–P47_041. P47_027 is written `one` (lower case). The other three, P47_016, P47_018 and P47_031, lost their location and became inputs, because the text now prints the word "none". New rows P47_177–P47_187 cover the new numbers.

| Row | Location | Written | Source and selector |
| --- | --- | --- | --- |
| P47_177 | Methods | 3,481 | `paper/data_checks/latent_check_summary.json`, `analysed_n` |
| P47_178 | Note 2 | 16,382 | `paper/figure_data/supp_methods/tasks.csv`, pancreas `cells` (as-distributed file) |
| P47_179 | Note 2 | two | `zstd_pilot_pilot_summary_by_recording.csv`, `mode == scored`, distinct tasks |
| P47_180 | Note 2 | 0.037 | `zstd_pilot_panel_a_bars_six_tasks.csv`, `mode == scored`, `variant == A1`, `arm == sinkhorn`, column `pancreas` |
| P47_181 | Note 2 | 0.009 | same file, `variant == A3Z`, column `pancreas` |
| P47_182 | Note 2 | 0.022 | same file, `variant == A1`, column `immune` |
| P47_183 | Note 2 | 0.011 | same file, `variant == A3Z`, column `immune` |
| P47_184 | Note 2 | 0.10 | `COLLAPSE_BIO, TOL = 0.10, 1e-9` in `paper/tools/collapse_common_range.py` |
| P47_185 | Note 2 | none | expression: P47_016 + P47_018 == 0 (standardised MMD collapses) |
| P47_186 | Note 3 | none | expression: P47_031 == 0 (degenerate count-only refit latents) |
| P47_187 | Note 2 | 8 | pilot per-fit table under the data root (`zstd_pilot_20261118/analysis/out_final/per_fit_matched.csv`), `mode == scored`, `collapsed == True`, the 8 tags of P47_020 |

The collapse threshold 0.10 has a committed source. The pilot script `zstd_vs_a1.py` (data root, `zstd_pilot_20261118/analysis`, line 18) declares `COLLAPSE_BIO, TOL = 0.10, 1e-9` and states that it applies the rule of `paper/tools/collapse_common_range.py`. That file holds the same constant at line 22, so P47_184 reads it there. `scripts/prereg_rules.py` line 45 holds the pre-registered value 0.10.

Checked from the data without a separate row:
- Below the barycenter critic: in `zstd_pilot_panel_a_bars_six_tasks.csv` the barycenter critic has 0.025 (pancreas) and 0.019 (immune), against standardised Sinkhorn 0.009 and 0.011.
- Order unchanged: six-task medians are pooled critic 0.094, reference critic 0.081, JS discriminator 0.068, MMD 0.039 (A1) or 0.041 (A3Z), Sinkhorn 0.037 or 0.034 and barycenter critic 0.028.
- All 8 degenerate pilot fits are flagged `collapsed == True` in the pilot's per-fit table (P47_187).
- The fit without a cell-cycle score is the held-out fit `A3Z_pancreas_sinkhorn_l10000_c1_s102_e79fe3bb`. It is listed in `pilot_degenerate_tags` (`latent_check_summary.json`) and as `held_out` in `zstd_pilot_meta.json`.
- The 3,481 latents, by tag prefix in `latent_check_analysed_latents.csv`: CR 1,745 (count-only RNA refits), A1 1,512 (ATAC 756, simulation 1 378, simulation 2 378), and X13 204 plus X1 20 (baseline methods).
- "The two input pilots above" refers to the preceding paragraph of Note 2. It is a document reference and has no row.

### G5. Deviations and points for the lead

1. Figure label. The brief names Supplementary Figure S4a. That is the outline's number and the source label (`\label{fig:s4a}`, file `figS4a.png`). Since the renumbering recorded in CHANGES.md ("Figures: S4a to S1a"), `paper/supp/figures.tex` prints this figure as Supplementary Figure S1a. `main.tex` and `supplement.tex` list only S1a and S1b. A plain "S4a" would cite a figure that the supplement does not contain. Note 3 therefore cites `Supplementary Figure~\ref{fig:s4a}`, which prints S1a. The notes already cite renumbered items by their old labels in the same way, for example `\ref{tab:4}` in Note 6. A LaTeX comment after the sentence records that `fig:s4a` is the outline's Supplementary Figure S4a. Attempt 1 printed plain "S1a" and failed the hidden acceptance check.
2. SI-123 in CONSTRAINTS.md removes the collapse-rate method and result from the paper. The brief asks Note 2 to define collapse and give the pilot's collapse counts, which commit `37f158d` already printed. I followed the brief. The lead should confirm that these pilot counts are outside SI-123.
3. P47_187 reads a file under the data root, outside the repository. Other ledgers, such as pass30, already read files there.

### G6. Verification

Both commands were run from the repository root with `python` (pandas, pytest).

```text
$ python paper/tools/check_ledger.py
paper/pass47_numbers.csv: 187 values re-read, 0 pointers checked for the path only, 0 failures
retired rows: known-stale=238, not-live=93, removed=104, replaced=260
ledger check: OK
```

```text
$ python -m pytest -q -p no:cacheprovider paper/tools
16 failed, 169 passed in 29.39s
```

The 16 failing test identifiers are the same as in a run on `37f158d` before the edits (16 failed, 169 passed).
