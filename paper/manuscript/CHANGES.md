# Changes from the outline to the BMC Bioinformatics manuscript

Source: `paper/outline_clean.tex` (the outline with every tracked change accepted). Outputs: `paper/manuscript/main.tex`
(manuscript, Springer Nature template `sn-jnl`), `paper/manuscript/supplement.tex` (Additional file 1),
`paper/supp/tableS10.tex` (Table S10 moved out of the outline), `paper/manuscript/check_conversion.py` (number listing and
conversion checks). `paper/outline.tex`, `paper/outline_clean.tex` and every other existing file are unchanged.

## Summary
- Commits on branch `manuscript-bmc` after tag `manuscript-bmc-base`, one per step of section 4 (steps 1 and 2 in one
  commit; steps 8 and 9 needed no change to the text, see below), plus this file:
  - c964356 Additional file 1: supplement.tex and Table S10 file.
  - 674cc59 steps 1 and 2: accepted text in the template; scaffolding removed.
  - d3ac97f step 3: lists written as paragraphs.
  - 3c83075 step 4: repeats removed.
  - 41b4dac step 5: provenance removed.
  - f8c0b5f step 6: wording, British spelling, abbreviations.
  - acf4e95 step 7: figure order and legends; check script.
  - final commit: CHANGES.md and the citation and word-count checks in check_conversion.py.
- Counts: main.pdf 31 pages, supplement.pdf 28 pages (build output). Main text, Background to Conclusions: 5,457 words;
  four main-figure legends: 309 words (white-space count of `check_conversion.py`, LaTeX commands removed; the Table 1
  caption sits in `paper/table1.tex` and is not counted). Abstract: 330 words (`abstract_words.py`).
- No number, sign, rounding, claim, rule, analysis, figure file or plotted value was changed. The only values that no longer
  appear are the search year and two commit hashes (see Numbers).
- Only explicitly named files were staged (`git add -f <file>`); the app's own `.cli-subagents/` folder was never added.

## Changes by manuscript section

### Title page
- Title, short title, authors, affiliations, corresponding author and e-mail are the outline's own, in the template's
  commands, exactly as given in the lead's preamble. **To be confirmed by the first author** (decision 1 below). No other
  author block was looked for or used.

### Abstract
- Text unchanged word for word (330 words), as three paragraphs inside `\abstract{...}` with the headings Background,
  Results, Conclusions. It has no citations; its abbreviations (scVI, MMD) are spelled out in it.
- Keywords: the outline's five, now comma-separated in `\keywords{...}`. "adversarial learning" was kept although the
  collective term of the paper is "alignment penalties" (for the first author).

### Background
- `\qquad` indents and double spaces removed.
- First sentence: "Single-cell RNA-seq" became "Single-cell RNA sequencing (RNA-seq)" (abbreviation spelled out at first
  use).
- "penalizes", "minimizes" became "penalises", "minimises" (British spelling).
- iMAP sentence: "a critic with the gradient penalty of the Wasserstein generative adversarial network (WGAN-GP)" became
  "a critic in the form of the Wasserstein generative adversarial network with gradient penalty (WGAN-GP)", so that the
  abbreviation's expansion matches the list of abbreviations. Same claim.
- ResPAN sentence: "a Wasserstein GAN" became "a Wasserstein generative adversarial network (GAN)" (first use of GAN).
- "the single-cell integration benchmark scIB" became "the single-cell integration benchmark (scIB)".
- First supplementary pointer ("formulations in Supplementary Note 1") now names Additional file 1: "(formulations in
  Supplementary Note 1; all supplementary notes, tables and figures are in Additional file 1)".
- Literature-search sentence: dates removed (lead's point F2). Before: "In searches of OpenAlex, arXiv and Europe PMC run in
  October 2026 and repeated in OpenAlex and Europe PMC on 5 November 2026 for works published since 1 October 2026, we
  found no study ...". After: "In searches of OpenAlex, arXiv and Europe PMC, we found no study ...; this absence rests on
  those searches and is not exhaustive." The repeat search and its dates went with the dates. **Point for the first
  author**: a search date is normally reported.
- Removed: source comments, the comment "This section below should be a short sentence of two before the result", the
  commented-out image-GAN paragraph (not added back; SI-114) and the commented-out "this should be in methods" block.
- "cell-type classifier branches" kept (ordinary English; lead's point F7).

### Methods
- Run-in subheadings added: Backbone and decoders; Alignment penalties; Tasks and scores; Penalty-strength sweep (was a bold
  run-in); Matched batch removal and ranking; Replication across training seeds (was a bold run-in); Placement against
  standard tools; Secondary analyses; Use of large language models (was an italic run-in).
- Order: the replication paragraph now follows "Matched batch removal and ranking" instead of preceding it, because it uses
  $b^*$ and the first crossing, which that subsection defines. Its pointer "(next paragraph)" was removed for that reason.
  Text of both unchanged otherwise.
- First-crossing rule stated once (section 4, step 4). The label-transfer paragraph keeps the rule and now says it is
  "used for label transfer and for the direct biology check"; the direct-biology-check paragraph replaced its copy of the
  rule and the sentence "This replaces the earlier strength nearest $b^*$ on any crossing (Supplementary Note 10)" by
  "Penalties are read at the label-transfer strengths". Its closing sentence ("its strength rule changed after its first
  results (Supplementary Note 12)") is unchanged.
- Four-descriptive-views paragraph: "(Figure 3; Supplementary Figure S8)" became "(Supplementary Figure S8)", so that the
  first mentions in the body run Figure 1, Figure 2, Figure 3, Table 1, Figure 4 (lead's point F1).
- `Supplementary Table~\ref{tab:1}` written as "Supplementary Table S13" (the supplement is a separate document).
- "python package" became "Python package"; "minimizes" became "minimises"; "k-nearest-neighbor" became
  "k-nearest-neighbour".
- Removed: comment headers, history comments, "This should be in supplement / DONE" notes and the commented-out paragraphs
  (strength pilot, statistical analysis, follow-up experiment with its `\tbd{pre-check outcome for each arm}`).
- "Use of large language models" paragraph kept word for word, in Methods (lead's point F6).
- The barycenter-critic sentence ("In all 11 ranked real pairs the barycenter critic's highest batch score is the highest
  common batch score ...") stays here; its repeats in Results and Discussion were shortened to pointers (below).

### Results
- Each `\pp{Res-N}{lead}` label became a subsection; the lead sentence is the first sentence of the paragraph:
  Completed fits and matched batch removal (Res-1), Ranking at matched batch removal (Res-2), Replication across training
  seeds (Res-2b), Trade-off curves and Pareto frontiers (Res-3 and Res-3b), Collapse rate (Res-4), Label transfer and the
  direct biology check (Res-5), Placement against plain scVI and standard tools (Res-6).
- Res-1's lead "Which fits completed, and where batch removal could be matched." is a question; it became the subsection
  heading "Completed fits and matched batch removal" instead of a first sentence.
- Res-2b: "(Supplementary Table S9)" in the lead removed because the same paragraph ends with "(Supplementary Note 13;
  Supplementary Table S9)".
- Res-3b: "The barycenter critic's highest batch score was the highest common batch score in all 11 ranked pairs, whereas
  every other penalty reached beyond it (Supplementary Note 7)" repeated Methods; it became "In all 11 ranked pairs, every
  penalty other than the barycenter critic reached beyond the highest common batch score (Methods; Supplementary Note 7)".
- Res-5 split into two paragraphs (label transfer; direct check), text unchanged.
- `\ref{tab:3}` and `\ref{tab:4}` written as "Supplementary Table S12" and "Supplementary Table S14".
- Floats moved after the references (template order). Commented-out old Figure 3, Figure 4 and Figure 5 captions removed.
- Kept, under rule F9: the mean ranks of Res-2 (Figure 2b draws them; I did not confirm that it prints the values) and the
  collapse medians of Res-4 (34% and 3% in the text; Table 1 prints 34.2 and 2.8, a different rounding; the interval
  31%–78% is only in Supplementary Table S8). No value was shortened to a pointer.

### Discussion
- Disc-1 to Disc-3 are paragraphs; their labels removed. Pointers: "(Res-2b; Supplementary Note 13)" became
  "(Supplementary Note 13)"; "(Res-2)" became "(Figure 2)"; "(Res-3)" became "(Supplementary Figures S6 and S7)";
  "(Res-6)" became "(Figure 4; Supplementary Table S14)" (the items those Results paragraphs cite).
- Disc-4 and Disc-5 (bullet lists) became five paragraphs under a "Limitations" subheading; each bullet's text kept, in the
  same order. The bullet "One penalty sets the scale of the comparison: in all 11 ranked real pairs ... (Supplementary Note
  10)" repeated the Methods sentence; it became "One penalty sets the scale of the comparison: the barycenter critic fixes
  $b^*$, the cap of the hypervolume and the range of the collapse rate, and the cap and that range were chosen after the
  scores had been read (Methods)."
- Kept as limitations although Methods states them too: the Sinkhorn divergence is not an estimate of W1; the reference
  batch is chosen with the labels (the Discussion states them as limits of the comparison; rule wins over shortening).
- Removed: the Pass 7 and Pass 8 history comments.

### Conclusions
- The two bullets became two paragraphs. The second bullet's "(i) ... (Res-3); (ii) ... (Res-6); (iii) ... (Res-5); (iv)
  ... (Res-6)" became four sentences after "The following observations for scVI users come from the scores on these eight
  tasks and were not tested on independent data."; the Res pointers were dropped. Claims and numbers unchanged.

### List of abbreviations
- Kept the outline's entries except SD (standard deviation), which `main.tex` no longer uses (it appears only in Table S10,
  in the supplement). Added MINE, with the outline's own gloss ("adversarially trained mutual-information penalty"); the
  usual expansion of MINE is not in the outline, so it was not added (for the first author).
- `main.tex` defines every listed abbreviation at first use in the body: RNA-seq, scVI, JS, W1, WGAN-GP, GAN, MMD, OT,
  scIB-E, scIB, ATAC, kBET, PCA, KL, MINE.

### Declarations
- Eight `\subsection*` headings, named as BMC names them; the last is "Authors' information" ("Not applicable.").
- Ethics approval and consent to participate, Consent for publication, Competing interests: word for word.
- Availability of data and materials: the two bullets became one paragraph: "The fitting, scoring, analysis and figure
  code, with the inputs of the figure scripts, is in the repository github.com/kreid415/wasserstein-critic-deconfounding
  [release tag and DOI to be added]. The eight task files are the integration-task datasets of the single-cell integration
  benchmark, figshare article 12420968, version 8 (doi:10.6084/m9.figshare.12420968.v8)." Removed: commits 10a1ca5,
  8595a16 and 8073db6, the two file paths, "checksums in supplement" and "file checksums in Supplementary Table S1" (the
  rewritten supplement no longer prints checksums; lead's point F3).
- Funding, Authors' contributions, Acknowledgements: placeholders (below).

### Figures and Table 1
- Four `figure` environments after the references, `figures/fig1.png` to `figures/fig4.png`, in order; then Table 1 by
  `{\let\table\tableorg\let\endtable\endtableorg\input{table1}}`. No figure file, colour, panel or plotted value changed
  (SI-119); Figure 2a legend still describes the colour as biology at $b^*$ minus the row median (SI-120).
- Legend titles (first sentence, at most 15 words, ending with a full stop):
  - Figure 1: "Model." (unchanged).
  - Figure 2: "Ranking of the six penalties by biology at matched batch removal $b^*$." (unchanged). Added after "bar,
    lowest to highest rank over those tasks": "(a range of ranks, not a confidence interval)".
  - Figure 3: "Pareto frontier of each penalty: median over ..." became "Pareto frontier of each penalty. Median over ...".
  - Figure 4: "Placement against plain scVI (star) and standard tools with the batch-conditioned decoder: batch against
    biology score ..." became "Placement against plain scVI and standard tools with the batch-conditioned decoder. Batch
    against biology score ... (scANVI, scvi-tools adversary, PCA with 10 dimensions); star, plain scVI."
  - `\ref{tab:4}` in the Figure 4 legend written as "Supplementary Table S14".
- Figure legends: 309 words in all; each under 300.
- The outline's "Figures and tables" list removed (it described the figures for drafting).

### Additional files
- New section after Table 1: "Additional file 1. File name: supplement.pdf. File format: PDF (.pdf). Title:
  Supplementary Notes, Tables and Figures. Description: Supplementary Notes 1 to 13, Supplementary Tables S1, S2 and S4 to
  S15, and Supplementary Figures S1 to S9." It replaces the outline's "Supplementary material" listing (the paragraph, the
  bullet lists, the sentence about the removed Table S3 and the long Note 1 bullet). The file name is the built PDF's name;
  the authors may rename it.

### Supplement (Additional file 1)
- `supplement.tex` is the lead's tested file, unchanged (title lines kept): Notes 1 to 13, then Tables S1, S2, S4 to S15
  (S11 inside Note 9), then Figures S1 to S9, all by `\input` of the files in `paper/supp/`; no note, table or caption text
  copied into it. It cites nothing (the build checks this).
- `paper/supp/tableS10.tex`: the Table S10 float of `outline_clean.tex`, from `\begin{table}[t]` to `\end{table}`, byte
  for byte (`check_conversion.py` compares them); the source comment above it was dropped. This is the one copy of text,
  because Table S10 existed only inside the outline.

## Numbers
Command: `python paper/manuscript/check_conversion.py`. It lists the numbers of each paragraph of the outline's main text
(Abstract up to the supplementary listing, captions and Declarations included; comments, citation keys, labels, file
names, the `\hd` word budgets and the `\pp` labels removed) and of `main.tex`, then the distinct values that are new or
missing. Values written after a letter (S12, W1, F1) are not counted. Output:

```
== numbers per paragraph: outline_clean.tex (main text)
  [1] Background: Single-cell batch correction often adds an alignment penal: 1 1 0.1 3,000 160 195 0.02 2.20 2.17 0.04 34 3 3 5 +0.006 1 0 1 0.025 0.213 3
  [2] Adversarial methods use either a discriminator, which minimizes the Je: 1
  [3] A third route measures the distance between the latent batches directl: 1
  [4] Large benchmarks have compared batch-correction methods , but each met: 2026 5 2026 1 2026
  [5] Plain scVI and the six penalties share one backbone, scVI , implemente: 2 1 2
  [6] Model. Plain scVI and the six penalties share one scVI encoder - decod: 10 0
  [7] Each method adds a fixed penalty, weighted by a fixed strength, to the: 1 1 1 1 2
  [8] We benchmark the methods on eight integration tasks of the single-cell: 2,000 3 0.4 0.6
  [9] Penalty-strength sweep. We fit plain scVI and the six penalties on all: 0.1 3,000 100 102 0.01 0.03 10,000 30,000 0.03 3,033 4 4 10
  [10] Replication across training seeds. A smaller replication replaced the : 13 16 0 4 855 4 10 0.04 13 0.05 13
  [11] Strength has a different scale for each penalty, and a stronger penalt: 5 0.02 0.01 5
  [12] The main analysis is a descriptive ranking. For each task and decoder,: 6 1 10 10 11
  [13] We place the penalties against plain scVI and against standard tools: : 10 50 100 50 8 7 8
  [14] For each penalty we also report four descriptive views: collapse rate,: 7 9 0.10 95 0.10 3 11 10
  [15] Label transfer predicts each held-out batch's cell types from the othe: 15 9 10
  [16] A direct biology check reads neighbourhood purity, the share of each c: 15 1 20 10 12
  [17] Which fits completed, and where batch removal could be matched. All 3,: 3,033 447 448 5 8 11
  [18] Penalties are ranked by the biology they keep at matched batch removal: 2 2.20 2.40 4.60 5.00 2.17 4.67
  [19] Ranking of the six penalties by biology at matched batch removal b^* .: 1
  [20] Over the 13 ranked pairs, 160 of the 195 within-pair differences in bi: 13 160 195 15 0.02 4 0.04 44 55 17 25 27 30 2 11
  [21] The replication across training seeds reports whether the sweep's read: 895 0 4 855 40 0.456 0.00049 13 0.0156 7 13 2.20 2.67 13
  [22] The penalties kept similar biology up to the matched level and differe: 11 0.025 0.213 12 0.287 0.516 0.466 0.397 0.633 0.722
  [23] Each penalty's Pareto frontier gives the most biology it kept at each : 3 0 0.5 1 0.019 0.082 0.006 0.036 0.007 0.029 0.086 0.102 0.063 11 7
  [24] Pareto frontier of each penalty: median over the ranked real tasks (fi: 0 0.5 1
  [25] The collapse rate counts how often a penalty's fits lose 0.10 or more : 0.10 1 34 3 20 0 56 31 78 95 5 6 3 5 67 91 47 59
  [26] Label transfer and the direct biology check show small average changes: 0.001 -0.002 0.000 -0.006 +0.001 -0.067 11 0.073 0.005 9 12 -0.013 -0.001 -0.005 +0.001 -0.141 +0.115 21 48 0.390 0.399 0.007 12
  [27] At one strength chosen on other task families, the penalties gave at m: 4 3 4 5 5 4 4 36 -0.023 +0.045 +0.006 11 0.005 0.001 0.016 -0.0004 0.1 0.3 0.3 3 1 30 1 100 1 0 1 50 100 3 1
  [28] Placement against plain scVI (star) and standard tools with the batch-: 10
  [29] The penalty with the best mean rank depended on the decoder: the poole: 2 13
  [30] For users of scVI, the penalties kept similar biology at matched batch: 2 3 6
  [31] The six real tasks form four families, two of them nested pairs (the h: 10 0.04 11 10 10
  [32] The penalty fits use one backbone, scVI, with one fixed architecture a: 10 128 3 95 6 33 95 7
  [33] On eight tasks of the single-cell integration benchmark, six alignment: 2.20 2.17 160 195 0.02 3 5 +0.006 1 0 1 3 6 5 6
  [34] ATAC, assay for transposase-accessible chromatin; GAN, generative adve: 1
  [35] Not applicable. This study analyses only publicly available, previousl: 12420968 8
  [36] Repository github.com/kreid415/wasserstein-critic-deconfounding; fitti: 10 8595 8073 12420968 8 10.6084
== numbers per paragraph: main.tex
  [1] Background: Single-cell batch correction often adds an alignment penal: 1
  [2] Results: In an exploratory comparison on eight tasks of the single-cel: 1 0.1 3,000 160 195 0.02 2.20 2.17 0.04 34 3 3 5 +0.006 1 0 1
  [3] Conclusions: On these tasks the penalties kept similar biology at matc: 0.025 0.213
  [4] Adversarial methods use either a discriminator, which minimises the Je: 1
  [5] A third route measures the distance between the latent batches directl: 1 1
  [6] Plain scVI and the six penalties share one backbone, scVI , implemente: 2 1 2
  [7] Each method adds a fixed penalty, weighted by a fixed strength, to the: 1 1 1 1 2
  [8] We benchmark the methods on eight integration tasks of the single-cell: 2,000 3 0.4 0.6
  [9] We fit plain scVI and the six penalties on all eight tasks at ten stre: 0.1 3,000 100 102 0.01 0.03 10,000 30,000 0.03 3,033 4 4 10
  [10] Strength has a different scale for each penalty, and a stronger penalt: 5 0.02 0.01 5
  [11] The main analysis is a descriptive ranking. For each task and decoder,: 6 1 10 10 11
  [12] A smaller replication replaced the planned fixed-strength benchmark. F: 13 16 0 4 855 4 10 0.04 13 0.05 13
  [13] We place the penalties against plain scVI and against standard tools: : 10 50 100 50 8 7 8
  [14] For each penalty we also report four descriptive views: collapse rate,: 7 9 0.10 95 0.10 11 10
  [15] Label transfer predicts each held-out batch's cell types from the othe: 15 9 10
  [16] A direct biology check reads neighbourhood purity, the share of each c: 15 1 20 12
  [17] All 3,033 sweep fits and 447 of 448 baseline fits were scored, and eve: 3,033 447 448 5 8 11
  [18] Penalties are ranked by the biology they keep at matched batch removal: 2 2.20 2.40 4.60 5.00 2.17 4.67
  [19] Over the 13 ranked pairs, 160 of the 195 within-pair differences in bi: 13 160 195 15 0.02 4 0.04 44 55 17 25 27 30 2 11
  [20] The replication across training seeds reports whether the sweep's read: 895 0 4 855 40 0.456 0.00049 13 0.0156 7 13 2.20 2.67 13
  [21] The penalties kept similar biology up to the matched level and differe: 11 0.025 0.213 12 0.287 0.516 0.466 0.397 0.633 0.722
  [22] Each penalty's Pareto frontier gives the most biology it kept at each : 3 0 0.5 1 0.019 0.082 0.006 0.036 0.007 0.029 0.086 0.102 0.063 11 7
  [23] The collapse rate counts how often a penalty's fits lose 0.10 or more : 0.10 1 34 3 20 0 56 31 78 95 5 6 3 5 67 91 47 59
  [24] Label transfer and the direct biology check show small average changes: 0.001 -0.002 0.000 -0.006 +0.001 -0.067 11 0.073 0.005 9
  [25] The direct check is exploratory and descriptive (Supplementary Note 12: 12 -0.013 -0.001 -0.005 +0.001 -0.141 +0.115 21 48 0.390 0.399 0.007 12
  [26] At one strength chosen on other task families, the penalties gave at m: 4 3 4 5 5 4 4 36 -0.023 +0.045 +0.006 11 0.005 0.001 0.016 -0.0004 0.1 0.3 0.3 3 1 30 1 100 1 0 1 50 100 3 1
  [27] The penalty with the best mean rank depended on the decoder: the poole: 13
  [28] For users of scVI, the penalties kept similar biology at matched batch: 2 4
  [29] The design limits what the data can show. The six real tasks form four: 10 0.04
  [30] The ranking depends on how the scores are aggregated. The metrics are : 10
  [31] The penalty fits use one backbone, scVI, with one fixed architecture a: 10 128
  [32] Each task has one batch variable, and the ATAC tasks enter as gene-act: 3 95 6 33 95 7
  [33] On eight tasks of the single-cell integration benchmark, six alignment: 2.20 2.17 160 195 0.02 3 5 +0.006 1 0 1
  [34] ATAC, assay for transposase-accessible chromatin; GAN, generative adve: 1
  [35] * Ethics approval and consent to participate Not applicable. This stud: 12420968 8
  [36] * Availability of data and materials The fitting, scoring, analysis an: 12420968 8 10.6084
  [37] Model. Plain scVI and the six penalties share one scVI encoder - decod: 10 0
  [38] Ranking of the six penalties by biology at matched batch removal b^* .: 1
  [39] Pareto frontier of each penalty. Median over the ranked real tasks (fi: 0 0.5 1
  [40] Placement against plain scVI and standard tools with the batch-conditi: 10
  [41] Additional file 1. File name: supplement.pdf. File format: PDF (.pdf).: 1 1 13
== distinct values: outline 115, main.tex 112
== new in main.tex: none
== missing from main.tex: ['2026', '8073', '8595']
  2026: Large benchmarks have compared batch-correction methods , but each met
  8073: Repository github.com/kreid415/wasserstein-critic-deconfounding; fitti
  8595: Repository github.com/kreid415/wasserstein-critic-deconfounding; fitti
```

Explanation of every difference:
- Missing values. `2026` (with the `5` and `1` of the same dates; both still printed elsewhere): the search dates removed from
  the Background (F2). `8595`, `8073` (and the `10` of 10a1ca5, printed elsewhere): the commit hashes removed from
  Availability (step 5). No result value is missing.
- New values: none. Paragraph-level additions use values already printed: main [5] gains `1` ("Additional file 1", required
  by the journal); main [41] (Additional files entry) prints `1 1 13` (Additional file 1; Supplementary Notes 1 to 13).
- Values dropped from one paragraph but printed elsewhere: outline [1] last `3` is `\vspace{3pt}` before the keywords line
  (layout, not printed); outline [14] `3` is the removed "(Figure 3; ...)" pointer (F1); outline [16] `10` is the removed
  duplicate rule sentence's "(Supplementary Note 10)" (the label-transfer paragraph keeps "Supplementary Notes 9 and 10");
  outline [29] `2`, [30] `2 3 6` and [33] `3 6 5 6` are the digits of the labels Res-2b, Res-2, Res-3, Res-6 and Res-5 (now
  "(Figure 2)" and "(Figure 4; ...)" in main [28], and dropped in the Conclusions); outline [31] `11` and one `10` went with
  the shortened Discussion repeat of the barycenter-critic sentence ("all 11 ranked real pairs", "Supplementary Note 10";
  both still in the Methods paragraph, main [14]).
- Paragraph splits and moves: outline [9] and [10] lost their bold run-ins (now subsection headings) and changed order
  (main [9], [12]); outline [26] became main [24] and [25]; outline [31] and [32] became main [29] to [32]; captions moved
  after the references (main [37] to [40]). Numbers in each are identical.
- Numbers that looked wrong: none found. Checked against Table 1 by hand: the median collapse rates (34.2 and 2.8 printed as
  34% and 3%; three penalties at 0.0 with the unconditioned decoder; the barycenter critic's 20.0), the discriminator's 56
  on the human–mouse immune task, "MMD collapsed less often than the discriminator on 5 of the 6 real tasks" (pancreas
  ties at 0) and "6 to 33" counted fits per cell.

Citations: the same 45 keys are cited in `main.tex` and in the outline's main text; every key is in `paper/refs.bib`; the
supplement cites nothing (step 9 needed no change).

## Placeholders left
Written exactly so in `main.tex`:
- `[Funding statement to be added by the authors]` (Declarations, Funding)
- `[Authors' contributions to be added by the authors]` (Declarations, Authors' contributions)
- `[Acknowledgements to be added by the authors]` (Declarations, Acknowledgements)
- `[release tag and DOI to be added]` (Declarations, Availability of data and materials)

The outline's `\tbd` occurrences, all accounted for:
1. The macro definition `\newcommand{\tbd}[1]{...}` (preamble; removed with the outline preamble). The mock-figures
   comment that names "the outline's `\tbd{...}` macro" was removed with the comments.
2. `\tbd{pre-check outcome for each arm}`, inside the commented-out follow-up paragraph: removed with that block; not filled.
3. `\tbd{funding statement}`: replaced by the Funding placeholder.
4. `\tbd{authors' contributions statement}`: replaced by the Authors' contributions placeholder.
5. `\tbd{acknowledgements}`: replaced by the Acknowledgements placeholder.
6. `\tbd{release tag and commit of the submitted version}`: replaced by `[release tag and DOI to be added]` (the journal
   cites code by release tag and archive DOI; no commit).

`\res{...}`: only the macro definition existed in `outline_clean.tex`; no result placeholder was in use.

## Decisions open for the first author
None of these was decided by the conversion; the current text is kept at each spot.
1. Title, author list, affiliations and corresponding author: the outline's own block is used; to be confirmed.
2. Method naming, "JS discriminator" or "discriminator". Kept as printed at each spot. `main.tex`: "a Jensen–Shannon
   discriminator" (abstract), "the JS discriminator" (last Background paragraph); "the discriminator" everywhere else,
   Table 1 rows "discriminator". Figure 1 graphic "JS discriminator"; Figures S3, S7 and S8 "discriminator" (labels inside
   the images, as the instructions state; not re-read from the image files).
   Supplement: "JS discriminator" in Tables S2, S5, S6, S7, S8, S9, S10, S11 (Note 9), S12, S13, S14 and in Note 12. A
   change of a figure label needs the figure script re-run, with the first author's go.
3. Supplementary table numbers: Table S3 does not exist; numbering kept with the gap (Tables S1, S2, S4 to S15).
4. Release tag and archive DOI for "Availability of data and materials".
5. Open review findings (review-findings artifact b1383d68-b395-4868-aace-a3b0c01e8116), above all C-01 (Harmony,
   Scanorama, sysVI and PCA averaged over all their settings while penalties are read at one strength): untouched.
6. (F1) The main-figure pointer "Figure 3" was removed from the Methods paragraph on the four descriptive views, so that
   figures are first cited in order; Supplementary Figure S8 is kept there.
7. (F2) The literature-search dates were removed from the Background; a search date is normally reported.
8. (F3) The checksum pointers ("checksums in supplement", "file checksums in Supplementary Table S1") were dropped because
   the rewritten supplement no longer prints checksums.
9. Other points found: the keyword "adversarial learning" (MMD and Sinkhorn are not adversarial); the gloss of MINE in the
   list of abbreviations; the Additional file name `supplement.pdf`; "scalarization" kept with z because it is Li et al.'s
   term; the repository and data links stay in the Availability text rather than the reference list (live-page rule).

## Live-page differences
From `paper/manuscript/BMC_GUIDELINES.md` (the lead read the live pages; I did not re-read them):
- The page encourages the Springer Nature LaTeX template, so `main.tex` uses `sn-jnl` (the instructions allowed a plain
  article file only if no template was offered).
- Figure titles at most 15 words and legends at most 300 words: each legend now opens with a title sentence of at most
  15 words; the four legends total 309 words.
- Web links belong in the reference list: the repository and data links stay in Availability (the cited set is kept
  unchanged, as the instructions require); reported here.
- Figures are uploaded as separate files with the legends in the manuscript: the figure files are the existing separate
  files `fig1.png` to `fig4.png`; `main.tex` also places them after the references, which the lead's template asks for.

## Anything done less than or other than asked
- Steps 1 and 2 are one commit; step 8 (abstract) and step 9 (references) needed no text change, so they have no commit of
  their own. The abstract tool was not edited (the lead had already changed how it finds the abstract).
- I could not view PDF pages or run `tectonic` directly; the build script ran it. The lead views every page.
- I did not extract the zip into an empty folder and build from it (section 7 item 7): building needs `tectonic`, which only
  `build.py` can run here, and `build.py` builds from its own bundle folder. The zip is written from that bundle.
- Not done, by the addendum: the number ledger `paper/manuscript_numbers.csv`, the `check_ledger.py` change, saving the
  zip and PDFs for the first author.
- Methods order changed (replication after the definition of $b^*$), and the Res-1 question became a subsection heading
  instead of a first sentence; both are form changes, reported above.
- SI-115 (no repeats) was applied to repeated sentences only; no value was shortened to a pointer, because rule F9 keeps a
  value unless a figure or table prints the same value (correctness rule wins over shortening).

## Check results
Commands run from the repository root on the final tree; last lines verbatim.

`python paper/manuscript/build.py`
```
main.pdf: 31 pages, 4 of 4 images embedded
supplement.pdf: 28 pages, 10 of 10 images embedded
note: main: 52 underfull boxes (not a failure)
note: main: BibTeX Warning--empty pages in goodfellow2014generative
note: main: BibTeX Warning--empty pages in gulrajani2017improved
note: main: BibTeX Warning--empty pages in cuturi2013sinkhorn
zip: paper/manuscript/build/wcd_bmc_manuscript_sources.zip (48 files)
build: OK (0 problems, 4 notes)
```

`python paper/tools/abstract_words.py --tex paper/manuscript/main.tex`
```
abstract words (final text, markup and placeholders removed): 330; hyphen-split count 344; placeholders dropped: 0 (0 words of placeholder text); limit 350
```

`python -m pytest -q paper/tools`
```
134 passed in 18.44s
```

`python paper/tools/check_ledger.py`
```
ledger check: OK
```

`python paper/tools/accept_changes.py --check`
```
paper/outline_clean.tex: up to date
```

`python paper/manuscript/check_conversion.py` (number listing above; last lines)
```
== citations: 45 keys cited in main.tex, 45 in the outline's main text
== first mentions: Figure 1, Figure 2, Figure 3, Table 1, Figure 4; keywords: 5; placeholders: 4 present
== words (white-space split, commands removed): main text Background to Conclusions 5457, main-figure legends 309
conversion checks: OK (0 problems)
```
The forbidden-string search of `check_conversion.py` (main.tex and supplement.tex, comments included; `\includegraphics`
and `\input` arguments excepted, because they are the bundle paths the build needs) found no commit hash, "commit",
"branch" (other than "classifier branches"), "Pass ", month with a year, "pre-regist", "registered", `\tbd`, `\res`, `\pp{`,
"Res-", "Disc-", "Writer's outline" or file path.
