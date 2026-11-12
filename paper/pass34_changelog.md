# Pass 34: the first author's annotations on the PDF

Request: revise `paper/manuscript/main.tex` and the supplement after the first author's 15 annotations on the Pass 33 PDF.
Base commit `3e076f9`. Rules SI-78, SI-114, SI-115, SI-119, SI-121 to SI-125 still apply. The frozen working outline
(`paper/outline.tex`, `paper/outline_clean.tex`) is not edited. No statement about Scanorama's results or settings was changed
(the sentences that name Scanorama are word for word as before; the one from the removed Methods subsection on placement is
moved word for word into the Results). No citation added or dropped (`check_conversion.py`: 44 keys cited, the same set as
before). The paragraph on large language models is word for word as before.

## 1. What was done for each annotation

| # | Annotation (short) | What changed, and where |
|---|---|---|
| 1 | Abstract Results read like methods | Abstract, Results: one clause on what was compared, then four findings in words (similar biology at matched removal; differences at strong settings; no consistent gain over batch-conditioned plain scVI; the tools and scANVI). 109 words (white-space split), 1 numeral ($+0.006$). The sentence on Harmony, Scanorama, sysVI and scANVI is word for word as before (Scanorama rule). Whole abstract 260 words (`abstract_words.py`). |
| 2 | First sentence gives no background on batch correction | Abstract, Background: opens with the task (technical differences between batches; correction must remove them without erasing biology), then the alignment penalty and the open question. |
| 3, 4 | Define the scVI loss; "you can't just refer to an scVI loss" | Methods, Study design and model: new display equation `eq:scvi` (notation of `eq:s1-gen`, Supplementary Note 1) before Figure 1, with sentences on the reconstruction term (ZINB likelihood, its mean, dispersion and dropout probability; the mean depends on the batch label with the batch-conditioned decoder) and the KL term (keeps each posterior close to the prior; weight rises with the epoch, Note 1). Figure 1 legend: "the scVI loss (Equation 1)". Alignment penalties: "$\mathcal{L}_{\mathrm{scVI}}$ is the scVI loss of Equation 1". KL is now defined in the Methods; the Limitations say "KL warm-up". |
| 5, 11 | Selection-score weights are a default; no-scaling sentence to the supplement | Methods, Tasks and scores: both sentences removed; one sentence remains ("Where a single number is needed, the batch and biology scores are combined with scIB's weights into the selection score (Supplementary Note 3)"). Note 3 already states $S=0.4B+0.6C$ and "Unlike scIB's overall score, these means use no scaling across methods": nothing added. The Limitations keep a sentence on aggregation (see 13). |
| 6 | Show the strength range explicitly | Methods, Strength sweep: "ten strengths in half-decade steps, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1,000 and 3,000" (the list of Note 4). Ledger rows P34_S01 to P34_S03. |
| 7 | Methods figure for finding $b^*$ | Main Figure 2 is `figures/figS9.png`, placed directly after the paragraph with the four steps. `figS9.py` now also draws plain scVI's batch score $b_0$, the highest batch score all six penalties reach $b_{\mathrm{common}}$ (grey lines) and $b^*$ (dashed), two equal arrows showing that $b^*$ is halfway, and short labels to the right ("$b_{\mathrm{common}}$: all reach", "$b^*$: halfway", "$b_0$: plain scVI"). The three penalties, their colours, the open circles at the first crossing and the grey crosses at unused crossings are unchanged; no marker shape per penalty (SI-119). $b_{\mathrm{common}}$ and $b^*$ are read from `paper_numbers.json` and recomputed from `curves.csv` (the lowest of the six penalties' highest batch scores; halfway), with assertions. The legend walks through the four steps and names $b_0$ = 0.402, $b_{\mathrm{common}}$ = 0.642 (set by the barycenter critic, not shown; checked by a one-line computation on `curves.csv`) and $b^*$ = 0.522. |
| 8, 14 | Replication is a supplemental analysis | Methods subsection "Replication on new seeds" and the Results paragraph removed. Notes 4 (design: five new seeds, the two sweep strengths around the first crossing, plain scVI refitted), 10 (agreement rule fixed before any replication fit was scored) and 13 (biology read at the sweep's $b^*$; rule: four gaps of 0.04 or more keep their sign and positive mean Kendall's $\tau_b$ by a one-sided sign-flip test; result: all four kept their sign, $\tau_b$ 0.456, $p=0.00049$, first-ranked penalty changed in 7 of 13 pairs, new-seed leaders; the rule does not test the order of small differences) already hold all of it: nothing moved. The main text keeps one clause in the first Results subsection ("although on new seeds the four large differences kept their sign", pointer to Note 13). |
| 9 | Placement does not deserve a Methods subsection | Methods subsection "Placement against plain scVI and standard tools" removed. The last Background paragraph names and cites plain scVI, the adversarial batch classifier of scvi-tools (`gayoso2022python`), Harmony, Scanorama, sysVI and scANVI. The Results subsection on placement keeps the purpose and the one sentence on how settings are chosen ("Each penalty, Harmony, Scanorama and sysVI is read at one setting chosen on other task families, so that none is tuned on the task it is scored on; scANVI, the scvi-tools adversary and PCA have one fixed setting (Supplementary Notes 7 and 8)", word for word from the removed subsection). Note 7 holds the selection rule and the four families; Note 8 lacked the adversary's single setting and now says "The scvi-tools adversary also has one fixed setting." In the Methods on downstream checks one sentence defines "placement setting" (the setting chosen on other task families, Notes 7 and 8); the sentence that names Scanorama's placement setting is unchanged. |
| 10 | "at the smoothing used it does not estimate W1" is irrelevant | Clause removed from the Methods; Note 1 keeps it. |
| 12 | Critics need explicit descriptions and equations | Methods, Alignment penalties: critic estimate `eq:wk` (= `eq:s1-w1`), encoder penalty over active heads `eq:aw` (= `eq:s1-aw`), then one paragraph per critic with its target set: reference critic $T_k=\{u_j:s_j=r\}$, batch $r$ without a head, $r$ the batch of highest cell-type entropy because this favours evenly represented cell types (uses labels), stands for iMAP-type reference alignment; pooled critic $T_k=\mathcal{B}_{-k}$, stands for Beaconet-type alignment to the mixture of the other batches and makes the same comparison as MMD and the Sinkhorn divergence; barycenter critic, Wasserstein-2 barycenter `eq:bary` (= `eq:s1-bary`) with $|\mathcal{B}|$ equally weighted points, described as the closest of the three variants to IMGG-type alignment to a synthetic intermediate batch. MMD estimator written out (`eq:mmdhat`, = `eq:s1-mmd`, split over two lines); Sinkhorn divergence $S_\epsilon$ written out (`eq:sd`, = `eq:s1-sd`) with $\mathrm{OT}_\epsilon$ in words. The number of kernel widths is given as "several" because no ledger source holds it (Note 1 lists them). |
| 13, 15 | Ranking is misleading when differences are negligible; repeated "a different penalty led" | Ranking figure (`fig2.png`) moved to Supplementary Figure S7 with its legend (shortened, plus one sentence that the differences are small and the order changes). `figS7.png` is main Figure 3 and carries the first two Results subsections. First Results subsection reports the size of the differences (160 of 195 under 0.02, 4 of 0.04 or more; neighbouring penalties within seed variation, Note 6) and how far biology at $b^*$ lies from plain scVI's (new: 54 of the 66 readings within 0.02, median difference $-0.003$), and one sentence that the order is not informative. No mean ranks (2.20, 2.17, 2.67), no "best mean rank", no "led" or "leading" anywhere in the main text. Step four of the matched level: penalties compared by biology at $b^*$; ranks in the supplement (Note 6, Table S12). "ranked pairs" replaced by "pairs that are not low-signal" or "compared at $b^*$". Discussion and Conclusions organised around (a) interchangeable at equal batch removal and (b) no consistent gain over batch-conditioned plain scVI, then strong settings. Results on placement give the pattern by task from Table S14 (all six above on lung, immune and ATAC large; all six below on human--mouse immune; mixed on pancreas and ATAC small; 36 differences, median $+0.006$). Limitations: "The order of the penalties also depends on how scores are aggregated: it changed with min--max scaling or z-scores" (the named leaders moved to Note 6). |

## 2. Figure numbering

| Manuscript item | Image file | Script |
|---|---|---|
| Figure 1, model | `figures/fig1.png` | `paper/figure_scripts/fig1.py` |
| Figure 2, finding $b^*$ | `figures/figS9.png` | `paper/figure_scripts/figS9.py` (extended this pass) |
| Figure 3, biology at $b^*$ and at the strongest setting | `figures/figS7.png` | `paper/figure_scripts/figS7.py` |
| Figure 4, Pareto frontiers | `figures/fig3.png` | `paper/figure_scripts/fig3.py` |
| Figure 5, placement | `figures/fig4.png` | `paper/figure_scripts/fig4.py` |
| Supplementary Figures S1 to S6 | `figures/figS1.png` to `figS6.png` (S4a, S4b) | `figS1.py` to `figS6.py` |
| Supplementary Figure S7, ranking | `figures/fig2.png` | `paper/figure_scripts/fig2.py` |
| Supplementary Figure S8, hypervolume | `figures/figS8.png` | `figS8.py` |
| (Supplementary Figure S9) | removed | |

Each main figure is a `[H]` float directly after the paragraph that first cites it, with a one-line comment above
`\includegraphics` naming its script (file name only: `check_conversion.py` forbids paths in comments). Figure 2 is included at
0.7 text width, its drawn width of 4.2 inches. Pointers changed: Supplementary Figure S6 legend ("Figure 3 compares ..."),
Supplementary Note 7 ("Figure 4 shows frontiers"), supplement title page ("Supplementary Figures S1--S8"), "Additional files"
("Figures S1 to S8"), `check_conversion.py` (first mentions Figure 1 to Figure 5). No other note or legend pointed to
Supplementary Figure S7 or S9 or to main Figures 2 to 4 (checked with a search over `paper/supp/*.tex`). The main text no longer
points to Supplementary Table S9 (reached through Note 13).

## 3. Statements that left the main text, and where they are

| Statement | Supplement |
|---|---|
| Selection-score weights; averaging without min--max scaling | Supplementary Note 3 (already there; the reason "so that a fit's scores do not depend on which other fits are scored" is not in Note 3 and was not added, as instructed) |
| W1 smoothing clause | Supplementary Note 1 (already there) |
| Ranks: rank 1 is most biology, mean over real tasks per decoder, simulations separately; range of ranks | Supplementary Note 6, Table S6 (already there) |
| Mean ranks and their order (2.20, 2.17; Sinkhorn second; MMD and discriminator last) | Supplementary Table S12, Supplementary Figure S7 (already there) |
| 44 of 55 adjacent pairs within the larger leave-one-seed-out error | Supplementary Note 6 (already there); the Results keep it in words |
| "Only 2 of the 11 first places held in all three leave-one-seed-out repeats" | moved to Supplementary Note 6 (new sentence; ledger P34_M01, P34_M02) |
| Leaders under min--max scaling and z-scores | moved to Supplementary Note 6 ("With either, the Sinkhorn divergence has the best mean rank with the batch-conditioned decoder. With z-scores, the discriminator has the best mean rank with the unconditioned decoder."), checked against `paper/figure_data/scaling_check_ranks.csv` (best mean rank per variant and decoder over ranked real tasks: minmax cond1 Sinkhorn 2.00, zscore cond1 Sinkhorn 2.00, zscore cond0 discriminator 2.83) |
| Replication design, rule and result | Supplementary Notes 4, 10 and 13 (already there) |
| Placement: tool list, selection rule, families, unconditioned results in Table S7 | Background and Results (tool list, rule sentence), Supplementary Notes 7 and 8, Table S4 (already there); the adversary's single setting added to Note 8 |
| Per-penalty counts above plain scVI (three to five of six) | Supplementary Note 7 (already there) |
| Pooled critic led in two of four decoder and seed combinations | Supplementary Table S12 and Note 13 (already there) |

## 4. New ledger rows (`paper/pass34_numbers.csv`, 30 rows; registered in `check_ledger.py` before `manuscript_numbers.csv`)

| Rows | Value(s) | Source |
|---|---|---|
| P34_S01 to P34_S03 | ten strengths, 0.1, 3,000 | `paper/figure_data/curves.csv` (MMD, strengths > 0: nunique, min, max) |
| P34_D01 | $d=10$ | `paper/figure_data/supp_methods/manifest.tsv` (selector of SM2_02) |
| P34_F01 to P34_F03 | $b_0$ 0.402, $b_{\mathrm{common}}$ 0.642, $b^*$ 0.522 (Figure 2 legend) | `paper/figure_data/paper_numbers.json`, `pair.atac_small.cond0.*` |
| P34_B01 to P34_B04 | 54 of 66 within 0.02; median $-0.003$ | `paper/figure_data/res3_curve_numbers.json` (new keys `n_bstar_within_002_of_plain`, `n_bstar_readings`, `median_bstar_minus_plain`); threshold from `res3_curve_numbers.py` |
| P34_A_*, P34_L_* (12 rows, no location) | penalties above and below plain scVI's selection score per real task, batch-conditioned decoder: lung 6/0, immune 6/0, ATAC large 6/0, pancreas 4/2, ATAC small 3/3, human--mouse immune 0/6 | `transfer_strength.csv` of the sweep analysis (the source of Table S14 and of P33-M13 to P33-M22) |
| P34_R01, P34_R02 | "All six ... above on lung, immune and the large ATAC task"; "all six ... below on human--mouse immune" | expressions over the rows above |
| P34_R03 | 36 differences | `transfer_strength.csv` (selector of P33-M19) |
| P34_R04, P34_R05 | Discussion: all six above on "three" real tasks and below on "one" | expressions over the twelve rows above |
| P34_M01, P34_M02 | Note 6: 2 of the 11 first places | `paper/figure_data/res2_seed_noise.json` (as P23N07, P23N08) |

`check_conversion.py` lists eight values new in `main.tex`: $-0.003$, 0.402, 0.522, 0.642, 1,000, 300, 54, 66; all are covered
above (300 and 1,000 are members of the listed grid, whose count, smallest and largest values are re-read; the grid is the one
printed in Note 4). `paper/manuscript_numbers.csv` regenerated: 285 superseding rows, 38 re-anchored in the new text.

## 5. Code and tests

- `paper/figure_scripts/figS9.py`: lines at $b_0$, $b_{\mathrm{common}}$ and $b^*$, two arrows, three labels outside the axes
  (axis width 3.30 -> 2.65 inches, top axis height 1.00 -> 1.25, figure height 4.05 -> 4.30, right limit one fifth of a decade
  wider); the old left-hand $b^*$ label removed; title changed; assertions that $b_{\mathrm{common}}$ is the lowest of the six
  highest batch scores in `curves.csv`, that $b^*$ is halfway, that the arrows stand right of the strongest strength, and that no
  label or the title runs off the figure. The written csv files (`figS9_points.csv`, `figS9_reading.csv`) are unchanged.
  Overlap check of `check_and_save`: no text overlaps.
- `paper/tools/test_figS9.py` (existing test extended, none added): recomputes $b_0$, $b_{\mathrm{common}}$ and $b^*$ from
  `curves.csv` and checks the three lines, the two arrows and the three labels at those levels; docstring and test-reason updated.
- `paper/tools/res3_curve_numbers.py`: three keys for biology at $b^*$ against plain scVI (committed with the Results, whose
  numbers they are); `paper/figure_data/res3_curve_numbers.json` regenerated, the 17 earlier keys unchanged.
  `paper/tools/test_res3_curve_numbers.py` (existing test extended): one assertion that the count is one reading per penalty and
  pair and that the within-0.02 count does not exceed it; the existing equality with the committed JSON runs every new line.
- `paper/tools/check_ledger.py`: `pass34_numbers.csv` registered. `paper/manuscript/check_conversion.py`: Figure 1 to Figure 5.
- No test deleted or added.

## 6. Commands run (from the repository root) and their last lines

| Command | Last line |
|---|---|
| `python paper/figure_scripts/figS9.py` | `mmd reading 0.6919432657179198 n_strengths 10 crossings 1 rank 2.0` (first line `figS9: saved; text overlaps: []`) |
| `python paper/tools/res3_curve_numbers.py` | JSON with `"n_bstar_readings": 66, "n_bstar_within_002_of_plain": 54, "median_bstar_minus_plain": -0.003` |
| `python paper/tools/make_manuscript_ledger.py` | `paper/manuscript_numbers.csv: 285 superseding rows (38 re-anchored, 225 not printed as a whole token or not distinctive, 18 printed more than once, no clear match, 4 spot kept by another meaning); 23 dependency copies` |
| `python paper/tools/check_ledger.py` | `ledger check: OK` |
| `python paper/manuscript/check_conversion.py` | `conversion checks: OK (0 problems)` |
| `python paper/tools/abstract_words.py --tex paper/manuscript/main.tex` | `abstract words (final text, markup and placeholders removed): 260; hyphen-split count 265; placeholders dropped: 0 (0 words of placeholder text); limit 350` |
| `python -m pytest -q paper/tools` | `142 passed` |
| `python paper/manuscript/build.py` | `build: OK (0 problems, 9 notes)`; the notes are five `Object @figure.N already defined` (one per `[H]` main figure, as in Pass 33 with four), the count of underfull boxes and three BibTeX empty-page warnings; no overfull box |

## 7. Not done or done otherwise

- The figure's labels and the new elements were checked by code (positions, overlaps, inside the figure), not by eye.
- The Methods give the MMD kernel as an average of Gaussian kernels of "several widths" rather than a count, because no ledger
  source holds the count; Note 1 lists the five widths.
- Commits follow the requested steps, except that the figure script and test were committed first, and the change to
  `res3_curve_numbers.py` went into the Results commit.

## After the independent fact review

An independent reader (read-only) checked the main text against the data and recomputed the listed numbers by hand; the lead
recomputed them with code. Seven findings were taken up in `main.tex` and in one legend of the supplement.

| Finding | What changed |
|---|---|
| 1. "No consistent gain over plain scVI" overstated the result: the pooled and barycenter critics scored above plain scVI on five of six real tasks, and each penalty on three to five | The text now says the gain depends on the task and not on the penalty, gives the range (three to five of six real tasks) and the median difference, and says where the gains of 0.02 or more are (immune and the large ATAC task). Changed in the abstract, Background, Results, Discussion and Conclusions; the Results subsection is now "Gain over batch-conditioned scVI depends on the task". |
| 2. "Interchangeable" overstated the result: four differences of 0.04 or more, all on the small ATAC task, kept their sign on new seeds | The text now says the penalties keep "similar biology at equal batch removal". |
| 3. "The order of the penalties is therefore not informative" contradicted Supplementary Note 13: ranks agreed between the sweep and the new seeds more than expected by chance | The text now says the order changed with the decoder and was only partly reproduced on new seeds, and that the penalties are not ranked in the main text because the differences are small. |
| 4. The exception was missing: on the small ATAC task with the batch-conditioned decoder every penalty kept less biology than plain scVI at b* | The Results now state it (0.034 to 0.080 less biology); "in most tasks" was added where the text compares the penalties with plain scVI. |
| 5. The rule that chooses placement settings and the term "task family" were used but not stated | The Methods name the four task families (pancreas, lung, the two immune tasks, the two ATAC tasks); the Results and Methods state the rule (the setting with the highest mean selection score on the real tasks of the other task families). |
| 6. Pointer: ranks within each task and decoder are in Supplementary Table S6 and Supplementary Figure S7, not Table S12 | The Methods point to Table S6 and Figure S7. |
| 7. Figure 2 legend: the dotted lines do not show the interpolation | The legend says the dotted lines join each crossing to its biology reading. |

Ledger and code for the new numbers:

- `paper/tools/res3_curve_numbers.py` has five new keys: the smallest and largest loss of biology at b* against plain scVI (small
  ATAC task, batch-conditioned decoder), the number of penalties below plain scVI there, the number of differences of 0.04 or
  more between two penalties, and how many of them are on the small ATAC task. `test_res3_curve_numbers.py` has two more
  assertions; no new test file.
- `paper/pass34_numbers.csv` has 23 new rows (53 in all): the loss, the counts of differences of 0.04 or more, tasks above plain
  scVI per penalty (3, 4, 5, 5, 4, 4; smallest three, largest five), differences under 0.02 in size (26 of 36), gains of 0.02 or
  more by task, the abstract's three and one, and the four task families (distinct sets of training tasks in the
  transferred-strength table). The anchor of `P34_R03` was updated to the new sentence.
- The largest loss: the lead's first wording said 0.081, taken from rounded table values. The data give 0.080 (0.0805 before
  rounding; the other five losses are 0.034, 0.034, 0.035, 0.047 and 0.063). The worker reported the disagreement; the lead
  corrected the text to 0.080 and added ledger row `P34_N01b` (54 rows in all).
- `manuscript_numbers.csv` was regenerated.
- The abstract is now 289 words (it was 260 before this review) and its Results part 129 words (it was 109); the limit is 350. The counts of 260 and 109 in section 1 and in the table of checks above are those of the text before this review.
- Checks after these changes: `ledger check: OK`; `conversion checks: OK (0 problems)`; `142 passed`; `check_tests: OK`;
  `build: OK (0 problems, 9 notes)`.
