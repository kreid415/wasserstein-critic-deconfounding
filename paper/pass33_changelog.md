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
| Background | 922 | 1,001 | 3 | 1 |
| Methods (with the 99-word paragraph on language models) | 1,823 | 1,887 | 67 | 42 |
| Results | 1,418 | 1,220 | 139 | 51 |
| Discussion (with Limitations) | 843 | 837 | 14 | 6 |
| Conclusions | 227 | 187 | 11 | 6 |
| Background to Conclusions | 5,233 | 5,132 | 234 | 106 |
| Main-figure legends | 305 | 316 | 7 | 7 |

Abstract by `abstract_words.py --tex`: 326 (limit 350). Display equations in the Methods: 5 (training loss, discriminator fool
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
| `python paper/tools/abstract_words.py --tex paper/manuscript/main.tex` | `abstract words (final text, markup and placeholders removed): 326; hyphen-split count 334; ...; limit 350` |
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
- Abstract 326 words, under the limit of 350 but above the aim of about 250.
- The four build notes above.

## Changes by the lead to the adopted draft

The second of two drafts was adopted (both by Claude Code, claude-opus-5-5 at xhigh effort; the first had longer sentences and more numerals). Eight sentences were then changed by the lead: in the Background, the sentence on how the adversary and the encoder are updated in turn, the reason a Wasserstein critic still gives a gradient when batches do not overlap, and "We find that" before the preview of the findings; in the Results, the opening of each of the four subsections and of the replication paragraph now states the question asked in varied forms. No number, citation or pointer was changed.

