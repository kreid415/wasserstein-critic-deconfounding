# Pass 33: narrative rewrite of the main text

Request of the first author (2026-11-11): the main text read as a list of single-line statements and provenance; rewrite it as a
narrative paper in the style of the author's original paper (Background that builds an argument, Results that say why each
experiment was done and what it means, Methods whose sentences carry their purpose, Discussion organised by finding). Base commit
`11322d5`. Only `paper/manuscript/main.tex` was rewritten; the supplement is unchanged. Title, authors, affiliations, keywords,
the paragraph on large language models (last Methods subsection), the Declarations and "Additional files" are word for word as
before; the only preamble change is `\usepackage{float}`.

## (a) Headings

| Section | Subsections (new) |
|---|---|
| Background | none |
| Methods | Study design and model (Figure 1 inline); Alignment penalties; Tasks and scores; Strength sweep and matched batch removal; Replication on new seeds; Trade-off curves and Pareto frontiers; Downstream biology checks; Placement against plain scVI and standard tools; Use of large language models (unchanged) |
| Results | Penalties keep similar biology at matched removal (Figure 2; replication as one paragraph, rule SI-115); Penalties differ mainly at strong settings (Figure 3); Downstream biology changes little near matched removal; A penalty adds little to batch-conditioned scVI (Figure 4) |
| Discussion | three run-in headings: **Similar biology at matched batch removal.** **Differences at strong settings.** **Little gain over batch-conditioned scVI.**; subsection Limitations (three paragraphs) |
| Conclusions | none |

Removed: Results "Completed fits and matched batch removal", Results "Collapse rate", Methods "Secondary analyses" (its content now in
the frontier and biology-check subsections, without the collapse rate), Table 1 and its `\input`, the citation `clopper1934use`.
Every figure is a `[H]` float directly after the paragraph that first cites it; after the bibliography only `\FloatBarrier` and
"Additional files" remain.

## (b) Words and numerals per section, before and after

Words: `check_conversion.words()` (commands removed, white-space split), figure environments excluded; equations included.
Numerals: `check_conversion.NUM` on its `printed()` text, pointer numbers ("Supplementary Note 5", "Figure 2") included.

| Part | Words before | Words after | Numerals before | Numerals after |
|---|---|---|---|---|
| Abstract | 325 | 326 | 20 | 11 |

The abstract row is the draft before the independent fact review; after the review fixes the abstract had 348 words (commit `3e076f9`).
| Background | 922 | 1,001 | 3 | 1 |
| Methods (with the 99-word paragraph on language models) | 1,823 | 1,887 | 67 | 42 |
| Results | 1,418 | 1,220 | 139 | 51 |
| Discussion (with Limitations) | 843 | 837 | 14 | 6 |
| Conclusions | 227 | 187 | 11 | 6 |
| Background to Conclusions | 5,233 | 5,132 | 234 | 106 |
| Main-figure legends | 305 | 316 | 7 | 7 |

Abstract by `abstract_words.py --tex`: 326 before the independent fact review, 348 after its fixes (limit 350). Display equations in the Methods: 5 (training loss, discriminator fool
loss, Kantorovich--Rubinstein form of W1, MMD penalty, matched level $b^*$). Sentences (scratch splitter at . ? ! before a
letter, figures and equations removed): 210, mean 23.9 words, 3 under 9 words. The base text, measured with a second scratch
splitter that does not split before a lower-case word, had a mean of 21.4, so the narrative sentences are somewhat longer on
average (29 long sentences were split after the first draft).

## (c) Removed kinds of detail and where the supplement holds them

| Detail | Supplement |
|---|---|
| Fit counts (3,033 sweep fits, 447 of 448 baseline fits, 855 planned and 895 replication fits, 783 reused fits, "no fit failed") | Supplementary Note 11, Supplementary Table S5 (and Notes 4, 8, 12, 13); one Methods sentence points to Notes 4 and 11 and Table S5 |
| Collapse rate: definition, results, Table 1, Clopper--Pearson intervals and their simulation | Supplementary Note 7, Supplementary Table S8 (`paper/table1.tex` stays in the repository, no longer built) |
| Adversary update steps and optimisers | Supplementary Notes 1 and 2 |
| Edge strengths added to the grid; extension step of the replication rule | Supplementary Notes 4 and 13, Supplementary Table S9 |
| Seed numbers (100--102, 0--4) | Supplementary Notes 2, 4, 5, 13 |
| Kernel bandwidths, Sinkhorn smoothing, fool-loss boundedness detail, reference batch lacking types in three tasks | Supplementary Note 1 |
| Tie rules; leave-one-seed-out detail (same seed left out of penalty and plain scVI) | Supplementary Notes 5 and 6 |
| Rule that picks the label-transfer strength | Supplementary Notes 5 and 9 |
| Low-signal gaps of each pair | Supplementary Note 5 |
| Sensitivity settings of the standard tools (50 principal components, 100 dimensions); tool grids | Supplementary Note 8, Supplementary Tables S4 and S15 |
| Transferred strength values; per-penalty counts and seed spread in the placement | not in the supplement: `paper/pass33_displaced.md` |
| Counts of comparisons inside a table (rare types 21 of 48; 17 of 25 and 27 of 30) | Supplementary Note 12 (21 of 48); the split by decoder is in `paper/pass33_displaced.md` |
| Provenance: when rules were written, the planned fixed-strength benchmark, the earlier reading of the biology check, the strength-rule change | Supplementary Notes 4, 10 and 12; one plain statement left in Limitations, pointing to Note 10 |
| Mean ranks other than the leaders (2.40, 4.60, 5.00, 4.67); replication mean ranks and task-family $p$ | Supplementary Table S12 and Figure 2b; Supplementary Note 13 |
| Hypervolume medians, unconditioned frontier ends, label-transfer distance maximum (0.073) | Supplementary Table S8, Supplementary Note 9; summary sentences in `paper/pass33_displaced.md` |
| Searched databases (OpenAlex, arXiv, Europe PMC) | not in the supplement: `paper/pass33_displaced.md` section 1 |

All 33 supplementary notes, tables and figures that the base main text pointed to are still pointed to (scratch check). No number
is new; the dropped numbers that no supplement file prints are 0.287, 0.397, 0.466, 0.516 and the signed $-0.0004$ (all in the
displaced file) and 91 (a collapse count).

## (d) Interpretive statements added, with the result that supports each

| Statement (where) | Supporting result |
|---|---|
| "This indicates that at matched batch removal the six penalties keep similar biology, and that the order of most neighbouring penalties lies within the variation between training seeds." (Results 1) | 160 of 195 differences under 0.02; 44 of 55 adjacent pairs within the larger leave-one-seed-out standard error; 2 of 11 first places held in all repeats |
| "This suggests that the large differences between penalties are stable across training seeds, whereas the identity of the leading penalty is not." (Results 1) | all four differences of 0.04 or more kept their sign; first-ranked penalty changed in 7 of 13 pairs (Supplementary Note 13) |
| "These results indicate that the choice of penalty matters mainly when a penalty is run strongly, and that with the batch-conditioned decoder the discriminator gave up the most biology at the highest common level of batch removal." (Results 2) | median range 0.025 at $b^*$ against 0.213 at the strongest settings; frontiers within 0.019 of plain scVI up to $b^*$; discriminator 0.082 below plain scVI against 0.006 to 0.036, lowest hypervolume |
| "This indicates that near matched batch removal the penalties changed little of the cell-type structure that a user would see, in line with their biology scores, and that the discriminator with the batch-conditioned decoder lost the most purity." (Results 3) | macro F1 median differences $-0.006$ to $+0.001$; purity $-0.013$ (discriminator, batch-conditioned) against $-0.005$ to $+0.001$; marker overlap 0.390 to 0.399; Harmony $-0.158$ for scale |
| "This indicates that, at a strength chosen without tuning on the task, adding a penalty changes batch-conditioned scVI little, and that plain scVI remains a strong candidate among the methods that do not train on labels." (Results 4) | differences $-0.023$ to $+0.045$, median $+0.006$; Harmony, Scanorama, sysVI above plain scVI on 1, 0, 1 of six tasks; scANVI trained with labels |
| "the Wasserstein critics, proposed to give the encoder a gradient where a discriminator gives little, had no consistent advantage" (Discussion) | pooled critic led with the batch-conditioned decoder, MMD with the unconditioned decoder, Sinkhorn divergence with the batch-conditioned decoder on new seeds |
| "One possible reading, which these results support, is that on these tasks the amount of batch signal removed, more than the form of the penalty, determines how much biology is kept up to the matched level." (Discussion) | near-ties at $b^*$ (160 of 195 under 0.02); median frontiers within 0.019 of plain scVI up to $b^*$ |
| "A possible reading ... is that strong alignment forces biological signal out of the latent code whichever penalty is used, at a rate that differs between penalties. Our results show this loss of biology but not its cause." (Discussion) | range 0.213 at the strongest settings; barycenter critic lowest biology in all 12 real pairs; discriminator frontier 0.082 below plain scVI; theory and studies cited in the Background |
| "For a user, how strongly a penalty is applied therefore deserves as much care as which penalty is chosen." (Discussion) | same results as the two rows above |
| "these results suggest that plain scVI is a strong candidate on tasks like these and that a strong penalty should be checked for loss of biology" (Discussion; also Conclusions) | Results 2 and 4 |
| "Strong alignment can therefore force biological signal out of the latent code." (Background) | the cited theory (zhao2019learning, wu2019domain) and studies (hrovatin2025integrating, maan2024characterizing), not this paper's results |

## (e) Commands run and their last lines

| Command | Last line |
|---|---|
| `python paper/tools/make_manuscript_ledger.py` | `paper/manuscript_numbers.csv: 285 superseding rows (47 re-anchored, 218 not printed as a whole token or not distinctive, 20 printed more than once, no clear match, 0 spot kept by another meaning); 23 dependency copies` |
| `python paper/tools/check_ledger.py` | `ledger check: OK` |
| `python paper/manuscript/check_conversion.py` | `conversion checks: OK (0 problems)` (new numbers: none) |
| `python paper/tools/abstract_words.py --tex paper/manuscript/main.tex` | `abstract words (final text, markup and placeholders removed): 326; hyphen-split count 334; ...; limit 350` (before the independent fact review; 348 after the review fixes) |
| `python -m pytest -q paper/tools` | `142 passed` |
| `python paper/manuscript/build.py` | `build: OK (0 problems, 8 notes)`; main.pdf 30 pages, 4 of 4 images |

Build notes: four new notes `tectonic warning: Object @figure.N already defined` (N = 1 to 4). They appear with the `[H]` floats
because the class loads hyperref before `float`, so each figure gets its PDF link target twice. The text names figures as plain
"Figure N" without `\ref`, so no link points to these targets and the printed pages are unaffected. Removing the notes would need a
preamble change beyond the one `\usepackage{float}` line the task allows; left for the lead. The other notes (underfull boxes,
three BibTeX "empty pages" warnings) are as before.

## Done less than or other than asked

- Background 1,001 words and Methods 1,887 words (the Methods figure includes the 99-word paragraph on language models), each at
  or slightly above the upper end of the suggested range (800 to 1,000 and 1,400 to 1,800).
- Abstract 348 words at the end of Pass 33 (326 in the draft before the independent fact review), 2 under the limit of 350 and above the aim of about 250. This count, like the 326 in the table and check lines above, is that of the draft before the independent fact review; the review fixes added scope text, and the abstract at the end of Pass 33 (commit `3e076f9`) had 348 words. Pass 34 rewrote the abstract (289 words).
- The four build notes above.

## Changes by the lead to the adopted draft

The second of two drafts was adopted (both by Claude Code, claude-opus-5-5 at xhigh effort; the first had longer sentences and more numerals). Eight sentences were then changed by the lead: in the Background, the sentence on how the adversary and the encoder are updated in turn, the reason a Wasserstein critic still gives a gradient when batches do not overlap, and "We find that" before the preview of the findings; in the Results, the opening of each of the four subsections and of the replication paragraph now states the question asked in varied forms. No number, citation or pointer was changed.

## Step B: supplement

Base commit `cff44d8`. The collapse rate is out of Additional file 1 (the stem "collaps" occurs in no `paper/supp/*.tex` file and not in
`paper/manuscript/supplement.tex`), and the statements listed in `paper/pass33_displaced.md` now stand in Notes 6, 7, 10 and 12.
`paper/manuscript/main.tex`, `paper/manuscript_numbers.csv`, `paper/outline.tex`, `paper/outline_clean.tex`, `paper/table1.tex`,
`CONSTRAINTS.md` and the figures are untouched. Notes other than 5, 6, 7, 10 and 12 are untouched.

### (a) Removed

| Where | What was removed |
|---|---|
| `supp/note7.tex` | the paragraph "Collapse." and the paragraph on the illustrative simulation of interval coverage |
| `supp/note5.tex` | "collapse rates," from the sentence on what non-dominated shares, single-strength placement and the direct biology check retain |
| `supp/note10.tex` | "Collapse rates used all fitted strengths."; "Collapse intervals assume independence despite shared seed references."; the sentence on the hypervolume cap and main-text collapse range now reads "The hypervolume cap was set to the highest common batch score after examining the uncapped areas. The uncapped hypervolume remains in Supplementary Table S8." |
| `supp/tableS8.tex` | the columns $n$, Coll. all, $n_c$ and Coll. common (both parts) and the caption sentences on collapse; the table keeps Penalty, HV, HV$_{\mathrm{all}}$ and Non-dom.; `longtable` column specification and every `\multicolumn{8}` are now 4 |
| `tools/make_supp_supp-analysis.py` | the read of `collapse_common_range.csv`, the collapse columns of `row_s8`, the `collapse_n` entry of the value `make_s8` returns; the assertions on the all-strength collapse counts went with them. Kept: the non-dominated count check, the check that hypervolume is missing exactly where the capped hypervolume is missing, and the check that no fit diverged or gave a non-finite latent (`s.diverged == s.nonfinite_latent == 0`) |

Table S8 was regenerated with `python paper/tools/make_supp_supp-analysis.py`; `note9_table.tex` came out byte for byte as committed.
Left in place and unused by the manuscript: `paper/tools/collapse_common_range.py`, `paper/tools/make_table1.py`, their tests and data
files, `paper/table1.tex`. The frozen working outline `paper/outline.tex` still describes the collapse columns in its own text and
inputs the changed note and table files; it was not updated.

### (b) Where each displaced statement now stands

| Entry of `pass33_displaced.md` | New place |
|---|---|
| 1. searches of OpenAlex, arXiv and Europe PMC | `note10.tex`, new last paragraph "Literature search." (no number, so no ledger row) |
| 2. barycenter critic's lowest biology (0.287 to 0.516), lung example (0.466, 0.397; 0.633, 0.722) | `note7.tex`, new paragraph "Strong settings." |
| 2. unconditioned-decoder frontier ends (0.007 to 0.029), hypervolume medians (0.086 to 0.102; 0.063), hypervolume and non-dominated share describe other aspects | `note7.tex`, same paragraph |
| 3. 44 of 55 adjacent pairs, split 17 of 25 and 27 of 30 | `note6.tex`, one sentence at the end of the last paragraph (also prints 44 and 55) |
| 4. counts above plain scVI (3, 4, 5, 5, 4, 4), the 36 differences ($-0.023$ to $+0.045$, median $+0.006$, 11 below 0.005, seed standard deviations 0.001 to 0.016), transferred strengths | `note7.tex`, new last paragraph, after "Single-strength placement." |
| 5. marker-gene overlap 0.390 to 0.399, differences at most 0.007 | `note12.tex`, one sentence at the end of the last paragraph |
| the last five rows of section 3 (published methods) | not moved |

Section 2 also lists $-0.0004$ in signed form; it is not moved (Table S14's caption already says it unsigned).
Two wording choices: "maximum mean discrepancy, MMD" is spelled out at first use in Note 7, where the note has not defined it;
"Mean marker-gene overlap over the four tasks with a marker readout" adds the four tasks of Note 12's marker paragraph, from which the
data row (`task_group==real`, four RNA tasks) follows.

### (c) Ledger

`paper/pass33_numbers.csv` (61 rows), registered in `LEDGERS` of `paper/tools/check_ledger.py` before `manuscript_numbers.csv`. The file
is added with `git add -f` because `.gitignore` has `*.csv`, as for the other ledgers.

| Rows | What |
|---|---|
| `SA7_23` to `SA7_26` | retire the four anchors of the coverage figures in `supp-analysis_numbers.csv` (0.88, 0.83, 0.97, 0.95); the same four rows stay as dependencies of the two `expr=` rows below, as in `pass30_numbers.csv` |
| `SA7_20`, `SA7_21`, `SA7_26b` | dependency copies, unchanged, location empty |
| `P33-R01` to `P33-R07` | retire `P30-0273` (0.10), `P30-0280` (20,000), `P30-0283`, `P30-0284`, `P30-0285`, `P30-0286`, `P30-0287` (profiles, 0.3, 0.999, 0.003): same value, source, selector and format, location empty, `supersedes` set |
| `P33-M01` to `P33-M46` | the numbers moved in part C, each with its new location; source, selector and format copied from the row of `manuscript_numbers.csv` that carried the number (its `MS-` id is in the note), except the counts 3, 4, 5, 5, 4, 4, the smallest, largest and median difference ($-0.023$, 0.045, 0.006), whose only earlier rows were free-text rows of `pass9_numbers.csv` (item 203, path checked only): these have new selectors on the sweep-analysis `transfer_strength.csv` and are now re-read from data |
| `P24B1110` | dependency copy for the row of 0.007 (marker-gene differences), unchanged |

Rows retired: 11 (4 + 7). Rows added for moved numbers: 46 (12 in "Strong settings", 25 in the placement paragraph, 6 in Note 6, 3 in
Note 12) plus one dependency row. (The message of the ledger commit says 50; 46 plus the dependency row is right.) No row is deleted
from an older ledger. After the text commits, `check_ledger.py` failed on exactly these 11 anchors and on no other.
One change to `check_ledger.py` beyond registering the file: the aggregate `median` (one dictionary entry and the docstring line),
needed to re-read the median of the 36 differences; no other selector could.

### (d) Tests

No test of an earlier pass failed on the changed supplement files or Table S8 (those that read supplement files do so at their own
pass's commit with `git show`, or run the generator into a temporary directory). Two existing tests were extended; none was added or
deleted.

| Test | Change | Reason |
|---|---|---|
| `test_check_ledger.py::test_pass12_all_selector_kinds_pass` | one row `med`: median of 0.10, 0.13, 0.25, 0.30 is 0.19 | runs the new `median` aggregate, which no other test runs |
| `test_supp_analysis.py::test_tables_generate_and_local_global_check_refuses_a_wrong_record` | one assertion: four-column `longtable`, no `multicolumn{8}`, no "Coll" | the generator's new output form; the earlier assertions did not see the columns |

### (e) Commands run and their last lines

| Command | Last line |
|---|---|
| `python paper/tools/make_supp_supp-analysis.py` | `wrote .../paper/supp/tableS8.tex .../paper/supp/note9_table.tex` (`{'rows': 96, 'failed': 0} {'rows': 120}`) |
| `python paper/tools/check_ledger.py` | `ledger check: OK` (`pass33_numbers.csv: 61 values re-read, 0 pointers checked for the path only, 0 failures`) |
| `python paper/manuscript/check_conversion.py` | `conversion checks: OK (0 problems)` |
| `python -m pytest -q paper/tools` | `142 passed in 18.99s` |
| `python paper/manuscript/build.py` | `build: OK (0 problems, 8 notes)` |
| `python scripts/check_tests.py --base cff44d8` | not run to completion: `check_tests: pytest exited 2; fix failing tests first` (it collects the repository's own tests, which need `torch` and `scanpy`, absent in this environment) |

## Independent fact review and the lead's checks

A second reader that did not write the text (Claude Code, specialist RIGOR_REVIEWER, claude-opus-5-5, high effort, read-only) checked the rewritten main text sentence by sentence against the earlier main text and the supplement: about 210 sentences, every file read in full. It found every number, every pointer and the equations in agreement with the earlier text and the supplement, and reported 17 findings (2 major, 15 minor). The lead checked each against the text and took up all 17:
- major: the abstract now gives the scope of the result for Harmony, Scanorama and sysVI (settings chosen in the same way as the penalties' strengths); the Discussion no longer says that the results support a causal reading (it now says what the results are consistent with and that they do not test why).
- minor: in the abstract, "has rarely been tested" (not "is not known"), "where batch removal was not matched" after 0.213, "On these tasks" in the conclusion, and "combined batch and biology score" (not "overall score"); the large differences "keep their direction" on new seeds (not "are stable"); which penalty led in each of the four combinations of decoder and seed set; "Harmony, Scanorama and sysVI" where "the standard tools" would have included scANVI and the scvi-tools adversary; adversary training settings named as not shared; the full definition of the hypervolume; "median hypervolume"; the placement rule and the methods with one fixed setting stated exactly; "commonly handle batch in two ways, which can be combined"; critic-based methods differ "among other things" in the alignment target; "eight integration tasks of scIB".
The lead's check for step B passed except one item that was a fault of the check itself (it compared the last paragraph of Note 7 together with the closing command of the note); the paragraph is unchanged.

Not done in this pass: the caption of Supplementary Table S10 still has the word "exploratory" (rule SI-122); the file must equal the copy in the frozen working outline. The working outline still prints the collapse rate.

