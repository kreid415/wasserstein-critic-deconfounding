# Pass 50 notes: main text cut to the Nature Methods limit

Request (first author): "cut main text to 3000." Counted by `python paper/tools/nm_main_words.py` (Background, Results, Discussion with Limitations, Conclusions; no abstract, Methods, legends, tables or `\todo` notes).

## Word counts

| Section | Start | Final | Change |
|---|---:|---:|---:|
| Background | 1,030 | 839 | -191 |
| Results | 1,155 | 1,082 | -73 |
| Discussion (with Limitations) | 1,232 | 932 | -300 |
| Conclusions | 193 | 128 | -65 |
| Total | 3,610 | 2,981 | -629 |

Final output of `nm_main_words.py`, exactly as printed:

```
Background 839, Methods 2140, Results 1082, Discussion 932, Conclusions 128; main text (Nature Methods definition) 2981; limit 3000
```

Sentence length (helper `.cli-subagents/p50_stats.py`: citations, floats and `\todo` notes removed, split at sentence ends): mean 19.83 words before, 18.97 after (this helper's measure; the brief's measure gave 20.3 at the start); longest sentence 37 words; none over 40. No em dashes, no listed banned words, no "plain scVI".

Unchanged byte for byte (checked against HEAD by the helper): preamble to keywords, the whole Methods section, every figure and table environment, all headings and their order, both `\todo` notes, everything from the List of abbreviations to the end. All 50 citation keys are still cited (48 in the counted sections, as before); `\ref` targets and first-mention order are unchanged; no new Supplementary pointer was added.

## Removed or condensed

Background
- "Tung and colleagues found that even technical replicates could differ substantially ..." and the next clause: condensed; citations kept (`tung2017batch`, `goh2022batch`).
- "The two networks train together towards an equilibrium that balances removal of this information against accurate reconstruction of counts.": folded into the previous sentence ("while still reconstructing the counts").
- "This distance supplies a gradient for alignment even when the distributions have no overlap." and the W1 definition: merged into one sentence.
- "In their study of sysVI, Hrovatin and colleagues tested an adversarial conditional variational autoencoder and an adversarial method for multi-omics integration.": the two method names cut; the finding (mixing of unrelated cell types under imbalance, worse at higher strengths) is kept in the Background.
- "Maan and colleagues found that ..." and "Zhao and colleagues showed ..." attributions shortened; citations kept.
- Closing preview "A penalty did not replace the batch label, and most differences between tuned penalties were within seed noise ... Only three penalties reached strong batch removal, and the small median difference in biology favouring the pooled critic depended on the seeds and biology metrics used.": cut; all four findings are in the Results (subsections 2 to 6), the Discussion and the abstract. The preview keeps one sentence (strong default; small gain through extra batch removal).
- "The scvi-tools adversary, a batch classifier": the gloss "a batch classifier" cut; the Methods (Alignment penalties) describe it.

Results (wording only; every number kept)
- "MMD therefore improved the score on five tasks and every other penalty on all six.": cut; the preceding sentence now says "Every penalty improved the selection score on every task, except MMD on the small ATAC task", and Figure 3 panels a and b show the counts.
- "Unconditioned scVI scored higher on one task, the large ATAC task, and lower on the other five." became "Unconditioned scVI scored higher only on the large ATAC task." (same content; Figure 3 panel d).
- "... and only on the small ATAC task did we see larger differences." cut from the closing sentence of "The choice of penalty makes no difference at tuned strengths"; the exception stays in the two preceding sentences (six of the 14 differences on the small ATAC task; JS discriminator 0.015 to 0.031 above).
- Seed-omission paragraph: "for the pooled critic, reference critic and JS discriminator, respectively" dropped after its first use (order unchanged); all nine medians and the three strength counts kept ("two combinations out of 18" now "2 of the 18 ...", "five combinations out of 18" now "5 of 18", per the digit rule for denominators of 10 or more).
- Shared-level definition: three sentences merged into two; content unchanged.

Discussion
- "Holding the model, tasks and scores fixed let us distinguish the gain from adding a penalty from the differences among penalties.": cut; the design is stated in the Background ("In this work ... to isolate the effect of the penalty").
- "although the number of seeds limited our ability to detect small differences": cut here; the Limitations keep it ("With three seeds per strength ... differences below about 0.01 are difficult to detect").
- "Among the tools we tested that use no cell-type labels, only Harmony at its default size improved on conditioned scVI on most tasks.": cut; still in Results (Conditioned scVI is a strong default) and Conclusions.
- "When cell-type labels were available, scANVI improved on conditioned scVI on every real task, although several biology metrics use the same labels for scoring.": cut; still in Results (same subsection, with the label caveat).
- "In the sysVI study, Hrovatin and colleagues obtained their strongest batch correction with adversarial learning, but lost variation within cell types and merged types whose proportions differed across batches.": condensed to "The sysVI model was designed to avoid the loss of biology under strong adversarial alignment"; the merging of cell types is in the Background. The detail "lost variation within cell types" (a claim of the cited study, not ours) no longer appears.
- "To our knowledge, earlier work had not tested whether these families differ when each penalty is tuned for each task.": cut; the Background keeps "To our knowledge, no study has compared JS, W1 and MMD or OT penalties on the same model."
- "and omitted MMD, OT and Wasserstein penalties" (scIB-E): cut here; stated in the Background.
- "so the highest-scoring method received one and the lowest zero" and "scIB's weights": cut; the weights are in Supplementary Note 3 and the Methods name the selection score as a weighted mean.

Limitations
- "Scaling increased the number of tasks on which Scanorama scored above conditioned scVI from zero to two at 10 dimensions and from one to two at its default size. Harmony did so on fewer tasks at both sizes. For both tools, only the settings at 10 dimensions were tuned, and the default-size settings were fixed.": replaced by "Rescaling also changed the counts for Scanorama and Harmony (Supplementary Note 5 and Supplementary Table S9)." All values are printed in Supplementary Note 5 ("rising from zero to two at 10 dimensions and from one to two at its default size"; Harmony "from two to one ... from four to three"); the tuned-versus-fixed settings are in Results (Conditioned scVI is a strong default) and Supplementary Notes 7 and 8.
- The two rule (b) paragraphs merged into one; every value kept (36 of 36, -0.052 against -0.056, two tasks each, 27, 17, four, 0.02, 10 to 300, 0.3 to 100).
- "That note compares scores on five new training seeds for 20 strengths tuned on the original fits." reworded ("That note retests 20 strengths ..."); the sentence "We made analysis choices after seeing sweep scores (Supplementary Note~10)." is kept verbatim (SI-124).
- "(Methods, Data and tasks)" and "(Methods, Scores and comparison methods)" shortened to "(Methods)".
- Other Limitations sentences shortened without removing a claim; "latent dimensions" dropped from the list of things that may differ (the sentence still names the 10 latent dimensions used).

Conclusions
- "Among the six penalties from four penalty families": cut; the families are in the Methods (Data and tasks) and Limitations.
- "The pooled critic's small median advantage over the reference critic reversed when we omitted one seed or used the biology score under rule (b).": cut; still in Results (seed omission), Discussion and Limitations (rule (b)).
- "When cell-type labels were available, scANVI scored above conditioned scVI on every real task.": cut; still in Results.

## Number ledger

Added (`paper/pass50_numbers.csv`, appended to `LEDGERS` in `paper/tools/check_ledger.py`):

| id | written | supersedes | new anchor |
|---|---|---|---|
| P50_001 | 0.015 | P48_011 | "In five of these, the JS discriminator scored 0.015 to 0.031 above the other penalty." |
| P50_002 | 0.031 | P48_012 | same sentence |
| P50_003 | 0.005 | P48_013 | "The other eight were below 0.01, about the detection limit with three seeds given the median SE of 0.005." |
| P50_004 | 27 | P46_274 | "Of the 27 differences between tuned penalties beyond seed noise, 17 were outside the small ATAC task and four of these exceeded 0.02." |
| P50_005 | six | P48_009 | "Of the 14 differences beyond seed noise, six occurred on the small ATAC task." |
| P50_006 | five | P48_010 | "In five of these, the JS discriminator scored 0.015 to 0.031 above the other penalty." |
| P50_007 | three | P48_016 | "Only three biology losses exceeded 0.05, all on the small ATAC task, for the reference critic, pooled critic and JS discriminator (Table~\ref{tab:tuned})." |
| P50_008 | one | P48_029 | "Scanorama at its default size and PCA with 50 dimensions each did so on one task, and neither did so at 10 dimensions." |
| P50_009 | one | P48_030 | same sentence as P50_008 |
| P50_010 | 14 | P48_044 | same sentence as P50_005 |
| P50_011 | eight | P48_045 | same sentence as P50_003 |
| P50_012 | 21 | P48_070 | "After rescaling each metric across methods as in scIB, the tuned penalties scored above conditioned scVI in 21 of the 36 cases instead of 35." |
| P50_013 | 36 | P48_071 | same sentence as P50_012 |
| P50_014 | 35 | P48_072 | same sentence as P50_012 |
| P50_015 | 17 | P48_085 | same sentence as P50_004 |
| P50_016 | four | P48_086 | same sentence as P50_004 |

Each row copies written, source, selector and fmt unchanged from the old row. Count words such as "six" are matched by check_ledger through its WORDS map, as they were before this pass.

No row uses an `expr=` selector, so no dependency copies were needed. `.gitignore` matches `*.csv`, so `paper/pass50_numbers.csv` does not show in `git status`; commit it with `git add -f`, as for the earlier ledgers.

Retired (`paper/pass46_retired.csv`, kind `removed`, 11 rows), only values no longer printed as a number (sentence cut or reworded): P48_017 (one), P48_036 to P48_039 (six), P48_073 to P48_078 (six, five). Their content is still stated in words in the Results and shown in Figure 3.

Follow-up: an earlier version of this pass also retired the 13 still-printed rows now re-anchored as P50_004 to P50_016. Those 13 retirement lines were deleted, and every printed value is again re-read from the data.

`python paper/tools/check_ledger.py` ends with `ledger check: OK` (pass50: 16 values re-read, 0 failures).

## Numbers that may be wrong

None found. I did not re-derive values beyond the ledger check; no number was changed.

## Checks

| Check | Result |
|---|---|
| `python paper/tools/nm_main_words.py` | exit 0; 2,981 |
| `python paper/tools/check_ledger.py` | `ledger check: OK` |
| `python -m pytest -q paper/tools -p no:cacheprovider` | 16 failed, 170 passed; the same 16 tests as before the edit |
| `python paper/manuscript/check_conversion.py` | only the two known FAIL lines (cited set changed; first mentions ['Figure 1']) |
| `python paper/manuscript/build.py` | both PDFs built (main 34 pages, 5 of 5 images; supplement 18 pages); FAIL only on overfull boxes at main.tex lines 204 and 274, the two `\todo` paragraphs |
