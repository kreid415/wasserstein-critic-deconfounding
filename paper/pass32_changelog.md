# Pass 32 change log (2026-11-11): shorter text, same content

- Request of the first author: "reduce the length. Cut fluff, not content. Where possible, reduce sentence length and reduce verbosity", for the manuscript and Additional file 1.
- Edited: in `manuscript/main.tex` the abstract, Background, Methods, Results, Discussion (with Limitations), Conclusions and the four figure legends; the prose of Supplementary Notes 1 to 13 (`supp/note1.tex` to `supp/note13.tex`); the supplementary figure captions (`supp/figures.tex`).
- Not edited, and why: every table caption and Table 1's caption (most table files are written by generators and compared by tests; Table S10 must equal the outline's copy); the subsection "Use of large language models", the List of abbreviations and the Declarations; headings; tables and displayed equations; `outline.tex` and `outline_clean.tex` (the working outline keeps its wording; it shares the supplement files, so its supplement changes with them).
- Rule for every part (abstract, each section, each legend, each note, the captions file): the same numerals, number words, negations, inline formulas, citations and pointers to figures, tables and notes before and after; no part longer than before; mean sentence length not higher.
- How the work was run: two independent drafts by Claude Code (claude-opus-5-5, xhigh). The main text is the first draft's; the supplement is the second draft's, which found more filler in the notes and captions. The lead read every changed sentence of both adopted texts against the earlier wording and made the changes listed at the end of section (b). An independent reviewer then compared every changed paragraph (section f). Both drafts stopped short of the 2% the lead had set as the smallest cut for the supplement (0.3% and 1.4%); the notes were rewritten for brevity earlier the same day, and the lead accepts the smaller cut rather than lose content.

## (a) Word counts and sentence length

Words are white-space words of the printed text (commands, citation keys and labels removed); the subsection "Use of large language models" is not counted in Methods. The counts in this section are those of the Pass 32 result. Section (g) gives the counts after the label "exploratory" was removed, and Pass 33 (`paper/pass33_changelog.md`) then rewrote the main text.

| Part | Words before -> after | Change |
|---|---|---|
| Abstract | 330 -> 329 | -0.3% |
| Background | 984 -> 927 | -5.8% |
| Methods | 1,782 -> 1,728 | -3.0% |
| Results | 1,464 -> 1,421 | -2.9% |
| Discussion | 899 -> 851 | -5.3% |
| Conclusions | 229 -> 228 | -0.4% |
| **Main text (Background to Conclusions)** | **5,358 -> 5,155** | **-3.8%** |
| Four figure legends | 309 -> 305 | -1.3% |
| Supplementary Note 1 | 627 -> 617 | -1.6% |
| Supplementary Note 2 | 372 -> 369 | -0.8% |
| Supplementary Note 3 | 661 -> 660 | -0.2% |
| Supplementary Note 4 | 289 -> 284 | -1.7% |
| Supplementary Note 5 | 348 -> 348 | +0.0% |
| Supplementary Note 6 | 355 -> 354 | -0.3% |
| Supplementary Note 7 | 547 -> 544 | -0.5% |
| Supplementary Note 8 | 289 -> 288 | -0.3% |
| Supplementary Note 9 | 319 -> 317 | -0.6% |
| Supplementary Note 10 | 638 -> 634 | -0.6% |
| Supplementary Note 11 | 244 -> 244 | +0.0% |
| Supplementary Note 12 | 531 -> 527 | -0.8% |
| Supplementary Note 13 | 370 -> 368 | -0.5% |
| Supplementary figure captions | 662 -> 619 | -6.5% |
| **Supplement prose (notes and figure captions)** | **6,252 -> 6,173** | **-1.3%** |

Mean sentence length: main text 32.3 -> 22.1 words (167 -> 236 sentences; longest 107 -> 80 words); supplementary notes 13.6 -> 13.4 words.

## (b) Kinds of cut, by part

Every part keeps, by count, its numerals, number words, negations ("no", "not", "never", "none", "without"), citations,
pointers to figures, tables, notes and Methods, inline formulas and the defined terms; this was compared per part against the
base commit after each edit. Each entry gives the final wording; where a draft's cut was later undone, the entry says so.

**Abstract.** Long sentences split at semicolons and colons; "whether any penalty improves" -> "whether any improves";
"the highest and the lowest penalty" -> "the highest and lowest penalty". Two ledger anchors fix the word order of two clauses
(section d).
- "...MMD or the Sinkhorn divergence to scVI, fitted each at ten strengths..., and read biology at matched batch removal."
  -> "...we added to scVI a Jensen--Shannon discriminator, ... or the Sinkhorn divergence. We fitted each at ten strengths ..."
- "...on 1, 0 and 1; scANVI, trained with cell-type labels, scored..." -> "...on 1, 0 and 1. scANVI, trained with cell-type labels, scored..."

**Background.** Nominalisations to verbs, relative clauses removed, semicolon chains of methods split into one sentence per
method, two signpost sentences shortened or removed.
- "Each must balance the alignment of batches against the preservation of biological signal" -> "Each must balance aligning
  batches against preserving biological signal".
- "iMAP trained a critic in the form of the Wasserstein generative adversarial network with gradient penalty (WGAN-GP) and
  corrected every dataset towards one anchor dataset that is left unchanged" -> "iMAP trained a Wasserstein generative adversarial
  network with gradient penalty (WGAN-GP) critic and corrected every dataset towards one unchanged anchor dataset".
- "We benchmark discriminator-, critic-, kernel- and optimal transport-based alignment penalties ..." -> "We benchmark
  discriminator-, critic-, kernel- and OT-based alignment penalties ..."; the rest of the sentence is as before (a draft had removed
  the four category words and moved "standard baselines"; both were undone, see section f and the last paragraph of this section).
- Signpost shortened, not removed: "Alignment penalties have limitations that challenge their utility in practice." ->
  "Alignment penalties have practical limits." (a draft had removed it; the lead put it back in this shorter form).

**Methods.** Long sentences split (the two decoder settings, the edge strengths, the placement rule, the hypervolume, the
barycenter-critic caveat); abbreviations already defined in Background (JS, MMD, OT) not expanded again; "task and decoder
pair" -> "task--decoder pair" where no ledger anchor needed the old form; "the cap of the hypervolume and the range of the
collapse rate" -> "the hypervolume cap and the collapse-rate range".
- "We use two settings: a batch-conditioned setting in which the batch label is fed to the decoder, as scVI is usually run, and an
  unconditioned setting in which ..." -> "We use two settings. The batch-conditioned setting feeds the batch label to the decoder,
  as scVI is usually run. In the unconditioned setting ..."
- "..., which at the smoothing used is not an estimate of W1." -> "At the smoothing used, the Sinkhorn divergence does not estimate W1."
- "Strength has a different scale for each penalty, ..., so we do not compare methods at a fixed strength." -> "Each penalty's
  strength has its own scale, ... We therefore do not compare methods at a fixed strength."

**Results.** Long sentences split (replication, trade-off curves, Pareto frontiers, collapse rate, label transfer, placement);
wordy phrases shortened; one same-paragraph restatement removed and one folded into the next sentence.
- "The order of the penalties depended on the decoder." -> "The order depended on the decoder."
- "In 44 of the 55 pairs of penalties next to each other in a task's order" -> "In 44 of the 55 pairs of adjacent penalties in a
  task's order"; the sentence before it, "Most neighbouring readings were close.", restated this sentence and was removed.
- "These readouts show small average changes at the first crossing; the discriminator had the largest purity loss ..." ->
  "At the first crossing, the discriminator had the largest purity loss ..." (the small average changes at the first crossing are
  stated in the first sentence of the same subsection and by the numbers of this paragraph).
- "The replication across training seeds reports whether the sweep's readings at $b^*$ hold on new fits. A replication on 895 new
  fits (...) met its agreement rule (...), but ..." -> "The replication tested the sweep's readings at $b^*$ on 895 new fits
  (seeds 0--4): ... It met its agreement rule (...). However, ..."

**Discussion and Limitations.** Chains joined by "and ..., so ..." split; "are therefore descriptions of" -> "therefore describe";
two signpost sentences removed: "The design limits what the data can show." (opening the first Limitations paragraph) and
"Several factors are outside the scope of this comparison." (opening the paragraph that lists the factors held fixed and the
effect not tested).
- "the strengths of the placement and of the replication were chosen ..." -> "the placement and replication strengths were
  chosen ..." (the label that opened this sentence was removed later, section g).
- "; an illustrative simulation is in Supplementary Note 7" -> "(illustrative simulation in Supplementary Note 7)".

**Conclusions.** The 60-word first sentence split into four.

**Figure legends.** Semicolon lists split; "Rank within each task row (number) for each real task" -> "Rank (number) in each real
task's row"; "Selection scores are in Supplementary Table S14; the unconditioned decoder is in Supplementary Table S7." ->
"Selection scores are in Supplementary Table S14, and the unconditioned decoder in Supplementary Table S7."

**Supplementary Notes 1 to 13.** Only words without information: "The set $K_{\mathcal{B}}$ contains batches for which both
subsets are non-empty." -> "The set $K_{\mathcal{B}}$ contains batches with both subsets non-empty." (Note 1); "is not the
Jensen--Shannon divergence itself" -> "... divergence" (Note 1); "followed by an encoder update on that minibatch" -> "The
encoder then updates on that minibatch" (Note 2); "The replication prediction and agreement rule are described in
Supplementary Note 10." -> "Supplementary Note 10 describes the replication prediction and agreement rule." (Note 4); "Each
value is accompanied by" -> "Each value comes with" (Note 9); "The sweep itself supplied" -> "The sweep supplied" (Note 10); "The
same procedure is repeated after averaging" -> "This is repeated after averaging" (Note 12); "Their timing is disclosed in
Supplementary Note 10." -> "Supplementary Note 10 gives their timing." (Note 13). One pair of sentences was joined (Note 1: the minibatch with its
empirical distributions; two further joins in a draft, in Notes 1 and 2, were undone after the review, section f). Five sentences were split (Note 1 three, Note 2 one, Note 10 one), so that no note's
mean sentence length rose.

**Supplementary figure captions.** The key style of the main legends ("star, plain scVI") replaces verbs that only point at a
mark: "with plain scVI as a star, $b^*$ dashed and each standard tool's best selection-score setting in grey" -> "star, plain
scVI; dashed, $b^*$; grey, each standard tool's best selection-score setting" (S1); "Rows show ...; columns show tasks. Lines join
means over three seeds ..." -> "Rows, ...; columns, tasks. Lines join three-seed means ..." (S4a); "omission of each method
family ... or exclusion of the three silhouette metrics" -> "omitting each method family ... or excluding the three silhouette
metrics" (S2, S5); "Later crossings, marked by grey crosses, are ignored." -> "Later crossings (grey crosses) are ignored." (S9).

**Changes by the lead to the adopted drafts.** Main text: (1) the last Background paragraph again ends its first sentence with "compared with standard baselines" (the draft's "against standard baselines: the JS discriminator, ..." could be read as a list of the baselines); (2) "the reference, pooled and barycenter critics take five update steps per encoder step" (the draft dropped "update steps"); (3) the paragraph on the limits of alignment opens with "Alignment penalties have practical limits." (the draft removed the earlier opening sentence, "Alignment penalties have limitations that challenge their utility in practice."; the paragraph then gave no reason for the results it cites). Supplement: "The set $K_{\mathcal{B}}$ contains ..." and "Let $K$ denote ..." keep their first words (no sentence starts with a symbol); "encountered a memory or 32-bit index error" (the draft had "hit"); "the scvi-tools adversary" keeps its full name in Notes 9 and 10.

## (c) Repeats left for the first author

Statements that occurred in more than one place at the Pass 32 result; all were kept in Pass 32. The first was removed afterwards (section g), and Pass 33 rewrote the main text.

| Statement | Places |
|---|---|
| The comparison is exploratory (removed afterwards, section g) | abstract Results; Background last paragraph; Methods (strength sweep; direct biology check); Limitations first paragraph; Supplementary Note 10 |
| Penalties kept similar biology at matched batch removal and differed mainly at strong settings | abstract Conclusions; Results (trade-off curves); Discussion third paragraph; Conclusions second paragraph |
| Adding a penalty to batch-conditioned scVI gave at most a small gain | abstract Conclusions; Results (placement, first sentence); Discussion third paragraph |
| Comparisons with standard tools hold for the settings tested | Results (placement); Discussion third paragraph; Limitations second paragraph; Conclusions ("at the settings tested") |
| Small average changes from plain scVI at the first crossing | Results (label transfer, first sentence; the direct-check paragraph now only implies it); Conclusions second paragraph |
| Discriminator had the largest purity loss with the batch-conditioned decoder | Results (direct check); Conclusions; Supplementary Note 12 |
| Best mean ranks 2.20 (pooled critic) and 2.17 (MMD); 160 of 195 differences under 0.02; Sinkhorn divergence and pooled critic led on new seeds | abstract; Results; Discussion (names only); Conclusions; Supplementary Note 13 |
| The barycenter critic sets $b^*$, the hypervolume cap and the collapse-rate range, chosen after the scores had been read | Methods (secondary analyses); Results (Pareto frontiers, last sentence); Limitations second paragraph; Supplementary Notes 7 and 10 |
| scANVI is trained with the cell-type labels that biology metrics also use | abstract; Methods (placement); Results (direct check; placement); Discussion; Conclusions; Supplementary Notes 8 and 12 |
| The low-signal pairs are the immune task and both simulations with the batch-conditioned decoder | Methods (matched batch removal); Results (completed fits); Supplementary Notes 5 and 11 |
| Metrics averaged without scIB's min--max scaling | Methods (tasks and scores); Limitations second paragraph; Supplementary Note 3 |
| The Sinkhorn divergence at the smoothing used does not estimate W1; the reference batch is chosen with the labels | Methods (alignment penalties); Limitations fourth paragraph; Supplementary Note 1 |
| Harmony and Scanorama with 10 dimensions; at each tool's default size above plain scVI on more tasks | Methods (placement); Results (placement); Limitations second paragraph; Supplementary Note 8 |
| Collapse-rate intervals are nominal; fits of one seed share a threshold | Methods; Results ("nominal 95% interval"); Limitations fourth paragraph; Supplementary Notes 7 and 10 |
| KL warm-up does not complete on the shorter tasks while the penalty acts at full strength | Limitations last paragraph; Supplementary Notes 1 and 2 |
| These descriptive rankings do not establish a consistent ordering across tasks | Discussion first paragraph; Supplementary Note 13 |
| Run counts (3,033 sweep fits; 855 planned and 40 extension fits, 895 in all; 447 of 448 baseline fits) | Methods; Results; Supplementary Notes 4, 8, 11 and 13 |
| First-crossing strength rule and its change after the first results | Methods (label transfer); Supplementary Notes 5, 9, 10 and 12 |

## (d) What could not be shortened, and why

- Main text: 5,358 -> 5,155 words (-3.8%), not the 10% aimed for and just under the 4% the lead had set as the smallest cut (the changes after the independent review put 16 words back). Most sentences are numbers with their conditions, and splitting long sentences costs words back (one subject per new sentence). The larger gain is in sentence length (32.3 -> 22.1 words on average). The statements listed in section (c) occur in more than one place and were all kept; removing repeats is the remaining way to shorten the main text and is the first author's choice.
- Abstract: one word fewer. Its clauses are short claims with numbers, and two ledger anchors ("with the decoder given the batch label or not and three seeds"; "on five new seeds the four within-pair differences") fix two clauses.
- Supplement prose: 6,252 -> 6,173 words (-1.3%), under the 2% the lead had set. The notes average 13.6 words a sentence; nearly every word is a number, a definition, a condition, a pointer or part of one of about 150 ledger anchors. Half of the cut is in the figure captions, which now use the key style of the main legends ("star, plain scVI").
- Wording kept for ledger anchors in the main text: "the ranking rested on five real tasks: the pooled critic had the best mean rank, 2.20,"; "standard errors, and 2 of the 11 first places stayed first"; "(median $+0.006$), and 11 of them were smaller than 0.005 in size"; "and at each tool's default size Harmony ... and Scanorama with 100 dimensions on 3 and 1"; "Harmony, Scanorama and sysVI at their placement settings, and PCA with 10 dimensions".
- Pages: main.pdf and supplement.pdf keep their page counts (page counts are in the command results below).

## (f) Independent review of every changed paragraph

A second reader that did not write the text (Claude Code, specialist RIGOR_REVIEWER, claude-opus-5-5, read-only) compared all 63 changed paragraphs, before against after, for lost, changed, added or unclear content. It found no major problem and 18 minor ones. The lead checked each against the text.
- Taken up, 15: "the latter" names the Sinkhorn divergence again; "the reference batch lacks some cell types" (not "it"); the remark on Additional file 1 is back inside its parenthesis, so "Both" again follows MMD and OT; "have been widely applied" and "have been used" keep the earlier tense; the first sentence of the last Background paragraph again names the four families of penalty (discriminator-, critic-, kernel- and OT-based); "whole strength range"; the sentence after the agreement rule opens "By this rule,"; two colons that gave a reason are back in the Limitations ("The comparison is exploratory: ...", "... hold for the settings tested: ..."); "(MINE) was not tested here"; "The following observations"; in Note 1 the barycenter sentences, in Note 2 the two switching requirements and in Note 5 "or with new seeds" have their earlier form.
- Not taken up, 3: the opening sentences "The design limits what the data can show." and "Several factors are outside the scope of this comparison." stay removed, because both paragraphs stand under the heading "Limitations"; JS, MMD and OT are not spelled out a second time in Methods, because Background defines them and the List of abbreviations holds them.

## (e) Commands run on the final tree, from the repository root, and their last lines

```
python paper/tools/make_manuscript_ledger.py
  paper/manuscript_numbers.csv: 285 superseding rows (154 re-anchored, 111 not printed as a whole token or not distinctive, 18 printed more than once, no clear match, 2 spot kept by another meaning); 23 dependency copies
python paper/tools/check_ledger.py
  paper/pass31_numbers.csv: 39 values re-read, 0 pointers checked for the path only, 0 failures
  paper/manuscript_numbers.csv: 308 values re-read, 0 pointers checked for the path only, 0 failures
  ledger check: OK
python paper/manuscript/check_conversion.py
  == new in main.tex: none
  == missing from main.tex: ['2026', '8073', '8595']
  == words (white-space split, commands removed): main text Background to Conclusions 5259, main-figure legends 305
  conversion checks: OK (0 problems)
python paper/tools/abstract_words.py --tex paper/manuscript/main.tex
  abstract words (final text, markup and placeholders removed): 329; hyphen-split count 343; placeholders dropped: 0 (0 words of placeholder text); limit 350
python -m pytest -q paper/tools
  142 passed in 18.88s
python paper/manuscript/build.py
  main.pdf: 32 pages, 4 of 4 images embedded
  supplement.pdf: 27 pages, 10 of 10 images embedded
  note: main: BibTeX Warning--empty pages in goodfellow2014generative
  note: main: BibTeX Warning--empty pages in gulrajani2017improved
  note: main: BibTeX Warning--empty pages in cuturi2013sinkhorn
  build: OK (0 problems, 4 notes)
```

## (g) After delivery: the label "exploratory" (first author, 2026-11-11)

The first author asked why the text keeps saying "the comparison is exploratory" and does not want it declared (rule SI-122). Removed, with the facts each use introduced kept: main.tex abstract ("In an exploratory comparison on eight tasks" -> "On eight tasks"), Background ("The comparison is exploratory: every penalty is fitted ..." -> "Every penalty is fitted ..."), Methods sweep ("..., and the comparison is exploratory. It describes ..." -> "... The comparison describes ... and tests no hypothesis fixed in advance."), Methods direct biology check ("The check is exploratory: its rules followed ..." -> "Its rules followed ..."), Results ("exploratory and descriptive" -> "descriptive"), Limitations (two sentences now start with their reasons); Supplementary Note 10 (first sentence "The study is exploratory." removed) and Note 12 ("This exploratory analysis" -> "This analysis"). Left as it is: the parenthesis in the Table S10 caption (that file must equal the working outline's copy) and the working outline. Results on the final tree: abstract words (final text, markup and placeholders removed): 325; hyphen-split count 339; placeholders dropped: 0 (0 words of placeholder text); limit 350; == words (white-space split, commands removed): main text Background to Conclusions 5238, main-figure legends 305; conversion checks: OK (0 problems); ledger check: OK.

