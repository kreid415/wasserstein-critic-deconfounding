# Count-only refit: what changes in the five main figures, Table 1 and the claims of main.tex

Branch `refit-refresh` (off `redraft-text` d202ca2, with `supp-restore` merged as a fast-forward; commits debc503 and ade5933) in /home/kendall/offload_work/wcd_redraft. No manuscript text, `paper/figures/` or `paper/table1.tex` was changed. All numbers come from `paper/refit_refresh/claims_compare.csv` and `tuned_readings_compare.csv`, which are written by committed scripts from the three figure-data folders: original run (D/sweep_analysis_final_20261112), refit (a) (D/sweep_analysis_countrefit_a_20261126, biology = mean of the metrics that exist) and refit (b) (D/sweep_analysis_countrefit_b_20261126, the two isolated-label metrics dropped for every task). Line numbers are those of `paper/manuscript/main.tex` on `redraft-text`.

**Definition used everywhere:** the "tuned" reading is each method's best strength on its own task (`best_lam`, `best_S` of transfer_strength.csv). Nothing here uses the b*-matched strength.

## Read this first (caveats)
1. Only the four RNA tasks (pancreas, lung, immune, human-mouse immune) were refitted. The two ATAC tasks and the two simulated tasks keep their original fits in every run, so under rule (a) they are identical to the original; under rule (b) they change only because the biology score is defined differently.
2. Lung averages 5 biology metrics in both refit rules (its two isolated-label metrics are undefined in the count-only data); the original lung score averaged 7. So rule (a) and rule (b) give identical lung readings, and lung's biology score is defined differently from the original under either rule.
3. A change on lung or immune is "count-only input plus a different training length" (refit epochs: lung 246 to 400, immune 239 to 246, human-mouse immune 82 to 83), not a count effect alone. Immune was scored on the cluster with a fixed LISI seed.
4. Three seeds per strength: small changes are within seed noise. The comparison is descriptive.
5. ATAC peak-matrix fits (CP, 170 fits) are not in these runs; they are a supplement check only.
6. The count of tuned strengths that moved is **32 of 48 in (a) and 30 of 48 in (b)** (RNA readings; checked, and all 72 readings agree with the independent file tuned_readings_compare.csv to the last digit for strength, batch, biology and selection score). The `SUMMARY.md` of count_refit_comparison_20261126 says 22 of 48; I could not reproduce 22 from `best_lam` (it is 32) or from the transferred strength `lam` (24), so use 32 / 30. In (a), 15 of the 32 moves are a factor of 10 or more.

## Readings that moved (all penalties, tuned strength, selection score S = 0.4 batch + 0.6 biology)
| | original | refit (a) | refit (b) |
|---|---|---|---|
| Penalty readings above conditioned/plain scVI, RNA tasks (of 48) | 46 | 48 | 48 |
| Same, all six tasks (of 72) | 69 | 71 | 72 |
| Tuned strength differs from original, RNA (of 48) | - | 32 | 30 |
| Median change of best S vs original, by task (a): pancreas / lung / immune / human-mouse | - | +0.014 / +0.036 / +0.006 / +0.003 | not computed |

Median change of batch score at the tuned strength (a): lung +0.160, immune +0.031, pancreas +0.013, human-mouse +0.011; biology: lung -0.038, pancreas +0.010, immune -0.001, human-mouse -0.004.

Descriptive mean rank of the six penalties by best S over the six tasks (1 = best; the paper does not rank penalties, L236):
| decoder | penalty | original | (a) | (b) |
|---|---|---|---|---|
| conditioned | pooled | 2.33 | 4.17 | 3.83 |
| conditioned | discriminator | 3.67 | 2.50 | 2.50 |
| conditioned | MMD | 3.33 | 2.83 | 3.33 |
| conditioned | Sinkhorn | 3.00 | 3.50 | 3.83 |
| conditioned | reference | 3.83 | 4.00 | 3.00 |
| conditioned | barycenter | 4.83 | 4.00 | 4.50 |
| unconditioned | pooled | 1.50 | 2.00 | 2.00 |

So with the conditioned decoder the pooled critic goes from first to last (a) / fourth, tied with Sinkhorn (b) and the JS discriminator becomes first; the unconditioned order keeps the pooled critic first. Best penalty per task (conditioned): immune pooled to barycenter, human-mouse immune Sinkhorn to MMD, lung Sinkhorn to discriminator, pancreas pooled to MMD (a) or discriminator (b).

## Figure 2 and Table 1 (ATAC small, conditioned decoder; main.tex L146-168)
- Rule (a): identical to the original (ATAC small was not refitted). Figure 2 and Table 1 need no change.
- Rule (b): conditioned scVI's selection score falls 0.677 to 0.666 and the tuned strengths of MMD (10 to 300) and Sinkhorn (0.3 to 100) move; selection scores become JS discriminator 0.727, pooled critic 0.705, reference critic 0.697, barycenter critic 0.688, MMD 0.679, Sinkhorn 0.679, so Sinkhorn and MMD would no longer sit at or below conditioned scVI. Table rows and the L200 sentence "they ran from 0.3 for Sinkhorn to 100 for the JS discriminator" would change. See refit_table1_tuned_compare.csv.

## Figure 3 (scores, 2 x 2; L192-216)
- (a) Penalty cases above conditioned scVI: 33/36 to 35/36 (a), 36/36 (b). Median gain +0.015 to +0.017 (a) / +0.020 (b). Range stays -0.005 to +0.052 in (a); (b) is +0.005 to +0.089.
- Tools: Harmony at its default 50 PCs is above conditioned scVI on **4** tasks (was 3) in both rules; Scanorama at 10 dimensions on 0 (a) / 1 (b) tasks (was 1); Harmony 10 dimensions 2 (a) / 3 (b); PCA with 50 dimensions 1 (a) / 0 (b); scvi-tools adversary 3 and sysVI 2 unchanged.
- (c, d) Penalties on unconditioned scVI above conditioned scVI: 7/36 to 6/36 (a), 8/36 (b); median difference -0.026 to -0.021 (a). Unconditioned scVI is above conditioned scVI on 1 task (a) and 0 tasks (b).

## Figure 4 (batch vs biology; L212)
- Penalty cases with a higher batch score: 36/36 in all three runs. Median batch change +0.030 to +0.045 (a, b). Median biology change -0.003 to -0.005 (a) / 0.000 (b). Cases within 0.02 of zero biology change: 24 to 22 (a), 20 (b). Immune median biology change +0.054 to +0.042 (a) / +0.056 (b). Small ATAC unchanged in (a) (+0.134 / -0.069); (b): +0.159 / -0.057; cases with biology loss over 0.05: 3 (a), 4 (b).
- Tools: scvi-tools adversary median batch +0.013 to +0.018, biology -0.011 to -0.006; Harmony at 50 PCs batch +0.016 to +0.010, biology -0.044 to -0.014 (a).

## Figure 5 (strong settings; L228)
- Median highest batch gain over conditioned scVI (original, (a), (b)): pooled 0.094, 0.101, 0.101; reference 0.081, 0.085, 0.085; JS discriminator 0.068, 0.103, 0.103; MMD 0.039, 0.054, 0.054; Sinkhorn 0.037, 0.045, 0.045; barycenter 0.028, 0.038, 0.038. Still the same three penalties reach strong removal, but the JS discriminator is now the highest (it was third).
- Biology change at the shared level (median): pooled -0.049, -0.066, -0.056; reference -0.074, -0.074, -0.052; JS discriminator -0.146, -0.123, -0.113. Tasks on which each loses the least biology (pooled / reference / discriminator): 4/1/1, 3/2/1 (a), 2/2/2 (b). The three non-reaching penalties still reach the level on no task.

## Derived numbers the text cites from figure_data
- Seed noise (conditioned, tuned): gains above zero 33/36 to 35/36 (a) / 36/36 (b); more than 2 SE above zero 20 to 24 (a) / 27 (b); below -2 SE 0 in all; median SE of a gain 0.006 to 0.007; penalty pairs within 2 SE 75/90 to 76/90 (a) / **63/90** (b).
- Min-max scaling check (Limitations L250): penalties above conditioned scVI 33 to 35 unscaled and 20 to 21 scaled (a); 36 and 22 (b).

## Claims in main.tex that no longer hold (refit (a); (b) noted where different)
1. L19, L192, L216, L234: "no tool ... scored above conditioned scVI on more than three of six tasks": **false**; Harmony at 50 PCs is above on four tasks (a and b). The task-by-task list in L192 also changes (Scanorama 10 dimensions, Harmony 10 dimensions in (b), PCA 50 dimensions in (b)).
2. L19, L196: "33 of 36", "median gain +0.015": now 35 of 36 and +0.017 (a); 36 of 36 and +0.020 (b). L196 names three cases not above: now only MMD on small ATAC (a); none in (b). "All six penalties were above on large ATAC, immune, pancreas and lung" becomes five tasks (human-mouse immune added) in (a), all six tasks in (b). "20 more than 2 SE above zero" becomes 24 (a) / 27 (b); median SE 0.007; human-mouse median gain +0.002 becomes +0.005.
3. L19, L200: "75 of 90 within 2 SE" becomes 76 (a); under (b) 63 of 90 (70%), 27 beyond, 10 of them on small ATAC, so "the differences beyond seed noise are small except on the small ATAC task" needs rechecking under (b). The sentence "the other nine were smaller than 0.01" must be recomputed (14 beyond 2 SE in (a), 6 on small ATAC).
4. L212: median batch increase 0.030 and biology change -0.003, "24 of 36 within 0.02", immune +0.054, adversary +0.013 / -0.011 and Harmony +0.016 / -0.044: all change (values above). "Only the scvi-tools adversary and Harmony at its default size raised the median batch score" is not yet rechecked.
5. L216: "7 of the 36 cases ... the seventh was the JS discriminator on immune" becomes 6 of 36 (a); "none of the tools scored above conditioned scVI on more than three tasks" false (Harmony 50 PCs, four tasks); median -0.026 becomes -0.021. (Whether the six are exactly the six penalties on large ATAC is not checked.)
6. L228: all six medians and the three shared-level medians change; "the pooled critic lost the least biology on four of the six tasks" becomes three (a) / two, tied (b). The statement that the pooled critic loses the least in the median holds in (a) (-0.066 vs -0.074 vs -0.123) but **fails in (b)** (reference -0.052 vs pooled -0.056). This also touches L238 and L258 (Conclusions). "Only three penalties reach strong removal" still holds.
7. L250: "20 of the 36 cases instead of 33" becomes 21 instead of 35 (a) / 22 instead of 36 (b); "no standard tool gained from scaling" is no longer true by the net count in refit_claims_compare (3 tool-task cases in (a), 5 in (b); not checked case by case).
8. L248 (Note 10 on five new training seeds for 20 tuned strengths) refers to tuned strengths of the original run; 32 of the 48 RNA tuned strengths have moved, so Note 10 and Tables S10-S12 (restored supplement) are stale until the replication is rerun.
9. L133 and the todo marks "refresh after count-only refit" (L192-L228, L252) are consistent with this list; the Methods sentence on count-only design is now backed by data.
10. Not touched by the refit: Figure 1 (schematic), the Table 1 values and Figure 2 under rule (a), the tuned-strength definition (L170), the small-ATAC statements of L200 and L212.

## Mock-ups
Side by side (original | refit (a) | refit (b)), one labelled row per method as in the approved figures: mockup_fig2_methods, mockup_fig3_scores, mockup_fig4_batch-vs-biology, mockup_fig5_strong. Axis ranges are chosen per panel, so compare values, not heights. Figure 1 reads no data and is not redrawn.

## Not refreshed (full list with reasons: `paper/figure_data/REFIT_STATUS.csv`)
- Direct biology check and downstream numbers (res5_biology*.json, biology_check_* folders): needs a biology-check run on the refit latents; none exists. The old files are kept and are original-run values.
- Label transfer per cell type (label_transfer_types.csv, figS3_values.csv); replication tables (replication_*); placement_summary.csv; Figure S9 and S5 inputs.
- pareto_frontier.* and table1_collapse.csv (+ paper/table1.tex): their scripts stop on their own checks (a hypervolume drop that is no longer positive; immune conditioned decoder no longer low-signal). Left as original.
- b*-based tables (first_crossing_strength, label_transfer, res2, res3, res5_label_transfer, placement_components, collapse_common_range, sensitivity_ranks) were rebuilt from rule (a) only; the redraft does not read them. None was built for rule (b).
- 17 existing tests fail on this branch because they pin the original run's text or b*-based files (test_first_crossing_strength, test_pareto_frontier, test_pass23/24/28/31 edits and figure tests, test_replication_tuned, test_supp tuned-table check, test_table1, test_pass24_biology). They show which supplement tables and text must change; I did not edit or delete them. `check_tests.py` could not be run to completion (needs torch and pytest-cov in the environment, and refuses to run while tests fail).
