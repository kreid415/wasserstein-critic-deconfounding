# To-do text pass: change log

Applies the author's decisions (items 1-23 and the consistency items) to `paper/manuscript/main.tex`, the supplement and the
table generators. Every number comes from `paper/todo_numbers.csv` or a named file in `paper/figure_data*`. Items 19 and 20 are
not in the brief. All 22 `\todo` notes of the author are resolved and removed; the five `\todo` notes left are the ones the brief
prescribes (Supplementary Note 2, Supplementary Note 10, Supplementary Tables S10 and S11, main-text Limitations).

| Item | What changed | File and section |
|---|---|---|
| 1 | "latent code(s)"/"codes" -> "latent vector(s)" (Background, Methods, Figure 1 caption, Note 1); Figure 1 caption describes the redrawn image (latent vector $z$, batch label $s$, before/after panels, network-based and explicit penalties) | main.tex: Background, Study design and model, Alignment penalties; supp/note1.tex |
| 2 | Equation 1: `\underbrace` labels "reconstruction loss" and "KL regularization" (KL brace starts with `\vphantom{\sum_{g}}`); "The second term" -> "The regularization term" | main.tex: Study design and model |
| 3 | Only `eq:scvi` is numbered; every other display in main.tex and Note 1 is `equation*` (split kept), labels removed; no text cited a removed number | main.tex: Alignment penalties; supp/note1.tex |
| 4 | New sentence and unnumbered equation $\mathcal{L}_{\mathrm{scVI}}+(1-\beta_e)\,\mathcal{A}_{\mathrm{JS}}(z)$ after the JS paragraph; Note 1: "two hidden layers of 32 units", $\mathcal{A}_{\mathrm{JS}}$ evaluated at $z_i$, $\kappa=1-\beta_e$ "not tuned and falls during the KL warm-up" ("fixed" dropped); Table S6 "weight fixed" -> "weight not tuned" | main.tex: Alignment penalties; supp/note1.tex; supp/tableS6.tex |
| 5 | W1 defined in words, transport form (unnumbered), Kantorovich--Rubinstein sentence, dual form (unnumbered), critic sentence | main.tex: Alignment penalties |
| 6 | British -> American spelling throughout main.tex, supplement and notes; generator printed strings, docstrings and one error message (optimizer, standardization/standardized, normalized, neighbors, analyzed, license); "Acknowledgements" kept. Kept: the two error messages `unexpected optimiser` and `adversary optimisers differ` in make_supp_supp-methods.py, which `test_supp_methods.py::test_table_helpers_refuse_disagreeing_fits` matches (changing them fails that test). replication_tuned.py had no British spellings | all .tex; paper/tools/make_supp_tables.py, make_supp_supp-methods.py |
| 7 | History removed. Main text: Data and tasks ("where integer counts could be recovered", "selected on the retained cells"), Limitations (replication sentence + `\todo`). Note 1: reference-batch coverage from reference_batch_coverage.csv (every type on six tasks; human--mouse immune 14 of 19 with the five missing types; simulation 2 3 of 4). Note 2: pilot designs kept, all pilot results deleted (including the collapse counts), `\todo{Pilot reruns ...}` added. Note 4: 3,481 scored (3,033 + 448), 5 excluded, 3,476 used. Note 8: earlier-rule and replication-threshold text removed. Note 9: "Training used ...", GPU per task, run counts 3,033 / 448 / 170 only. Note 10: one sentence + `\todo`. Note 12: retitled "Count-only inputs and ATAC peak-matrix check", first paragraph rewritten as Methods. Tables S1 (caption), S2 (caption starts "Training settings.", Part C sentence), S4 (no "original"; computed sentence "Of the 3,481 scored fits, 5 were excluded as degenerate (Sinkhorn with the batch-conditioned decoder on simulation 2, 31 of 36 used), so 3,476 were used." before the unchanged final sentence), S10/S11 placeholder tables, S13 (new caption, one Training epochs column 400/400/246/83) | main.tex; supp/note1, 2, 4, 8, 9, 10, 12.tex; make_supp_supp-methods.py (S1, S2, S4); supp/tableS10, S11, S13.tex |
| 8 | Metrics named: PCR batch, batch ASW, iLISI, graph connectivity, kBET (what they test); NMI, ARI, cell-type ASW, isolated-label F1 and ASW, cLISI, cell-cycle (four RNA tasks), trajectory (immune tasks); `luecken2022benchmarking` and `buttner2019test` cited; "presevation" fixed | main.tex: Scores and comparison methods |
| 9 | "Penalties do not replace batch label conditioning" is now the first Results subsection with the fig_scores float under its heading; 1 task, 42 of 48 (median $+0.038$), 7 of 48 (median $-0.024$); fig_scores caption rewritten to describe the image only | main.tex: Results |
| 10 | Fixed selection-score sentences in Methods; "as defined in scIB" and the caption formula removed | main.tex: Scores and comparison methods; Figure 3 caption |
| 11 | All eight tasks in every count and median; "real" removed (main text, notes, S1 kind column, S5/S7/S8/S9 captions); exclusion rule in Methods; Note 3 degeneracy paragraph rewritten ("None of the RNA-task embeddings ..."); Note 11 shortened to under 120 words without result values; S5, S7, S8 now have Simulation 1 and 2 columns and count tasks out of eight (S7 last column = ledger: 8, 8, 8, 8, 7, 8; adversary 4, Harmony 3, Scanorama 0, sysVI 4, scANVI 8, PCA 0) | main.tex; supp/note3, 5, 6, 11.tex; make_supp_tables.py (TASKS = REAL + SIMS); tableS1, S5, S7, S8, S9.tex; figures.tex (S1a caption) |
| 12 | scANVI sentence cites Figure~\ref{fig:scores} (all eight tasks); `\todo` removed | main.tex: Results, tools subsection |
| 13-14 | Figure 4 caption describes panels a and b only; Results give 44 of 48 (exceptions on simulation 2), $+0.036$, 0.000, 30 of 48, three losses above 0.05 on the small ATAC task; tools: adversary $+0.018$/$-0.006$, Harmony 50 PCs $-0.001$/$-0.014$; new Supplementary Figure S2 (figS_value_grids.png) with label and caption, cited in Results | main.tex: Results; supp/figures.tex |
| 15 | New Methods paragraph on why scores are differences from conditioned scVI (0.556 to 0.863), ending with Supplementary Tables S5, S7 and S12 | main.tex: Scores and comparison methods |
| 16 | Fixed strong-settings sentence; eight-task medians (0.103, 0.095, 0.079, 0.048, 0.039, 0.029; $-0.066$, $-0.085$, $-0.123$); least loss 4/2/2 with the simulation 2 near tie (0.0006); "only Sinkhorn reached the shared level, on simulation 1"; title reworded; no "interpolat"; abstract, Discussion and Conclusions agree | main.tex: Results, Abstract, Discussion, Conclusions; Figure 5 caption |
| 17 | Main text keeps one sentence (plus a meaning sentence, no numbers); per-seed details (24 combinations; 3/7/3 changed; medians per seed) moved to a new paragraph in Note 6 | main.tex: Results; supp/note6.tex |
| 18 | Discussion paragraph "Previous studies compared ..." deleted; its last sentence moved unchanged to the first Discussion paragraph; `wang2019bermuda` (BERMUDA) added to the MMD list, `hu2022versatile` and `shree2023scdreamer` to the discriminator sentence; typos fixed | main.tex: Background, Discussion |
| 21 | Fixed Limitations sentence (33 of 48 instead of 47); Scanorama/Harmony rescaled counts moved to the Discussion paragraph citing `tran2020benchmark`; Note 5 and Table S9 use eight-task values (per-task scaled counts 5, 3, 6, 1, 4, 2, 6, 6; S9 rows = rescaled_score_check_summary.csv) | main.tex: Discussion, Limitations; supp/note5.tex; supp/tableS9.tex |
| 22 | "rule (a)/(b)" removed; fixed Methods sentence; Limitations paragraph with ledger `isolated_omitted.*` values; Table S14 footnote | main.tex: Scores and comparison methods, Limitations; supp/tableS14.tex |
| 23 | Discussion tie-breaker sentences (1.28, 1.26, about 3.5, about 4.8 to 5.6); new Methods subsection "Training time"; new Supplementary Table S15 (tableS15.tex, values copied from training_time_table.csv) input after S14 | main.tex: Methods, Discussion; supp/tableS15.tex; supplement.tex |
| Consistency: abstract | Eight tasks; 47 of 48, $+0.016$, 93 of 120, 7 of 48; three tools on four of eight tasks; strong removal and critic order as items 16-17 | main.tex: Abstract |
| Consistency: tools, gain, pairs | Tools per task from fig_scores_points.csv; gain 47 of 48, $+0.016$, $-0.005$ to $+0.052$, SE 0.007, 27 beyond 2 SE, task medians 0.040/0.035/0.005; pairs 93 of 120, 27 beyond (6 small ATAC, JS higher in 5 by 0.015 to 0.031; other 21 below 0.02, 15 below 0.01, 11 on simulation 1), SE 0.005 | main.tex: Results |
| Consistency: Note 6 | Barycenter lowest biology in 14 of 16 pairs (0.253 to 0.569); exceptions immune unconditioned (0.549 vs 0.569) and simulation 2 conditioned (0.226 vs 0.253); lung sentence kept | supp/note6.tex |
| Consistency: Discussion/Conclusions | Six-task claims removed; Conclusions without numbers (training-time tie-breaker in words) | main.tex |
| Consistency: file lists | Additional files and supplement title: Notes 1-12, Tables S1-S15, Figures S1a, S1b, S2 | main.tex: Additional files; supplement.tex |
| Consistency: abbreviations | Added ARI, ASW, cLISI, GPU, iLISI, LISI, NMI, PCR; American spellings | main.tex: List of abbreviations |

## Typing slips fixed in the author's new sentences

| Where | Slip | Fix |
|---|---|---|
| Abstract, Background | "Single-cell RNA-seq provide" | "provides" |
| Abstract, Background | "like Single-cell variational inference" (capital mid-sentence) | "single-cell" |
| Background, paragraph 2 | "learns to projection count data" | "learns to project count data" |
| Background, paragraph 2 | "an encoder represents each cell's" (missing relative pronoun, parallel to "a decoder that") | "an encoder that represents" |
| Background, paragraph 2 | "scVI conditioners the decoder" | "conditions" |
| Background, paragraph 4 | "while Autoencoder-based batch correction" (capital mid-sentence) | "autoencoder-based" |
| Background, paragraph 6 | "have compare" | "have compared" |
| Background, paragraph 6 | "comprehensibly" | "comprehensively" |
| Figure 1 caption | "the the latent vectors" (doubled word) | "the latent vectors" |
| Methods, before Equation 1 | "Kullback-Leibler" (hyphen) | "Kullback--Leibler (KL)" |
| Methods, comparison methods | "default dimension size for each method, At 10 dimensions" (comma before capital) | full stop |
| Data and tasks | "human–mouse" (Unicode dash) | `human--mouse` |

## Generator changes (both rerun; outputs byte-identical to the generators)

- `make_supp_tables.py`: `TASKS = REAL + SIMS` used for the columns and counts of Tables S5, S7, S8 and for the Figure 3 cross-check (now 120 cells compared); captions count tasks out of eight; "neighbors"/"neighbor count". `simulation_tuned.csv` unchanged.
- `make_supp_supp-methods.py`: Table S1 kind column (`RNA`, `gene activity`, `simulated, RNA`; the data value `real` in tasks.csv is unchanged) and caption; Table S2 caption and spellings; Table S3 spellings; Table S4 caption, with the excluded-fit sentence computed from `paper/figure_data/degenerate_embeddings.csv` and the run list (new optional argument `degenerate` of `table_s5`, read by `build`).

## Fact-review fixes

| # | Where | Change |
|---|---|---|
| 1 | Discussion, paragraph 2 | "larger differences occurred only on the small ATAC task" replaced by the 0.02 threshold and the JS discriminator's margins over the other five penalties on the small ATAC task and simulation 1 (by 0.006 to 0.031) |
| 2 | Results, "Conditioned scVI is a strong default"; Conclusions | "more than half of the tasks" -> "more than four of the eight tasks"; Conclusions: "the best scored above it on only half of the tasks" |
| 3 | Results, "The gain is extra batch removal at little cost to biology" | added the simulation 2 sentence (median changes $-0.001$ batch, $+0.025$ biology) |
| 4 | Supplementary Note 6, "Selection scores at tuned strengths" | added the seven tuned strengths at an end of the fitted grid |
| 5 | Methods, "Training time"; Table S15 caption | GPU sharing described as not held fixed; added the conditioned scVI fit count and that scANVI time includes its scVI pretraining |
| 6 | Results, Abstract, Discussion paragraph 3 | "removed the most batch effect" scoped to the median over tasks |
| 7 | Limitations | "the three shorter tasks" -> the immune, human--mouse immune and large ATAC tasks (Supplementary Tables S2 and S13) |
| 8 | Supplementary Note 2, paragraph 1 | "Each network" -> "The encoder and decoder each" |
| 9 | Results, "The choice of penalty makes little difference at tuned strengths" | removed `(Table~\ref{tab:tuned})` after "93 of 120 comparisons" |
| 10 | `make_supp_tables.py`, Table S8; `tableS15.tex` | Duplicate label: Table S15's label renamed to tab:s15time; Table S8 keeps tab:s15 (a standing test reads it). |
| 11 | `make_supp_tables.py`; Tables S5, S7, S8 | Tables S5, S7, S8 fitted to the text width (short task headers; adjustbox where needed). |
