# Changes from the outline to the BMC Bioinformatics manuscript

Source: `paper/outline_clean.tex` (the outline with every tracked change accepted). Outputs: `paper/manuscript/main.tex`
(manuscript, Springer Nature template `sn-jnl`), `paper/manuscript/supplement.tex` (Additional file 1),
`paper/supp/tableS10.tex` (Table S10 moved out of the outline), `paper/manuscript/check_conversion.py` (number listing and
conversion checks). `paper/outline.tex`, `paper/outline_clean.tex` and every other existing file are unchanged.

## Pass 47 (2026-11-28)

Supplementary Notes 2 and 9 describe the standardised-latent pilot and its fit count. Note 3 defines a degenerate embedding and reports the check across all analysed latents. Methods points to Note 3. The Pass 47 number ledger covers these additions, Note 12 and Tables S13 and S14.

Pass 47 fixes (fact review, wording only, no number changed): Note 2's pilot paragraph now says how the pilot differs from the input pilots, that its inputs and medians come from the as-distributed sweep rather than Figure 5a's count-only values, the per-task Sinkhorn values, the decision rule, a collapse definition, the degenerate fits and an untested explanation; Note 3 and Methods name the 3,481 latents behind the reported results, Note 3 says "degenerate" instead of "collapsed" and where the five fits appear; ledger rows re-anchored and P47_177 to P47_187 added (paper/pass47_detail.md, section G).

## Pass 44 (2026-11-18): scaling check at tuned strengths; best-of-grid sentences removed

- Supplementary Note 5 rewritten: min-max scaling of each metric across the 15 methods of Figure 3a at tuned settings (new Supplementary Table S9; paper/tools/rescaled_score_check.py with tests; data paper/figure_data/rescaled_score_check*.csv). Replaces the b*-based ranking figure (old Supplementary Figure S2, files figS5.png/pdf removed).
- Limitations: the scaling sentence now reports the tuned-strength check (20 of 36 vs 33 of 36); the sentences describing tuned gains as the best of the grid were removed from Results and Limitations (user rule of 2026-11-17).
- Methods: classifier depth stated (two hidden layers for both the JS discriminator and the scvi-tools adversary; 128 vs 32 units). Results: Figure 5b reading rule and lung seed sensitivity worded from the reading code (fig5_strong.py).
- Ledger paper/pass44_numbers.csv (31 rows) registered in check_ledger.py.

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


## Additions by the lead after the conversion run (11 November 2026)

### Commits in this branch
The commit hashes in the Summary above are those of the worker's own copy of the repository. In this branch the same commits,
with the same messages and file contents, are 1fc14f0 (was c964356), 673c248 (674cc59), 9c565d1 (d3ac97f), 891615d (3c83075),
00cdd7e (41b4dac), 8776953 (f8c0b5f), b39f59a (acf4e95) and 6d74a0f (the final CHANGES.md commit). The worker's copy also held
automatic checkpoint commits of the app's run-log folder; they changed nothing under `paper/` and were not brought over.
Before them: 7648b32 (tag `manuscript-bmc-base`), the lead's preparation (template files, `build.py`, `BMC_GUIDELINES.md`, the
abstract locator of `abstract_words.py` with its test). After them: cc9ec07 (number ledger), 89fee70 and 268dd2c (layout), and
the commit that adds this section.

### How the conversion was run
- Worker: Claude Code in a guarded loop on a copy of the repository. Attempt 1: claude-sonnet-5-5, effort xhigh. Attempt 2:
  claude-opus-5-5, effort xhigh. An independent pass/fail check, written by the lead from sections 5 and 7 of the instructions
  and kept outside the repository, tested each attempt. Before the worker started, the check failed on the untouched tree,
  rejected two known-wrong patches (a changed number; a kept commit hash and search date) and passed a plain mechanical
  conversion written by the lead.
- Both attempts were first marked as failed for one reason, which was a fault of the check and not of the work: the check's
  rule on which files may change did not ignore the app's run-log folder once the worker's automatic checkpoints had committed
  it. With that rule corrected, both attempts pass every item. The second attempt is the one in this branch, because it
  committed after each step of section 4 and removed the stated repeats; the first attempt (one large commit, repeats kept)
  was used as a second reading: 168 of its 202 sentences are identical to this one's.
- The lead's reading of the result: `main.tex` has 202 sentences; 115 are word for word from `outline_clean.tex`; the other 87
  are the headings, lead sentences, list-to-prose paragraphs, pointers and spelling changes listed above. Each was read against
  its outline sentence. No reworded sentence changes a value or a claim; one wording change to a claim about cited work is
  listed above for the first author (the iMAP sentence).
- The check was then tried on this result with deliberate errors: a changed number (0.456 to 0.465) and a date put back; it
  rejected both.

### Number ledger (section 7 item 3)
- `paper/tools/make_manuscript_ledger.py` (with `paper/tools/test_make_manuscript_ledger.py`) writes
  `paper/manuscript_numbers.csv`; `check_ledger.py` lists it last in `LEDGERS`. Output of the script:
  `paper/manuscript_numbers.csv: 309 superseding rows (160 re-anchored, 130 not printed as a whole token or not distinctive, 18 printed more than once, no clear match, 1 spot kept by another meaning); 23 dependency copies`
- Every one of the 309 earlier rows whose anchor was in `paper/outline.tex` and that no later ledger had superseded has one
  superseding row with `written`, `source`, `selector` and `fmt` copied unchanged. 160 rows have a location in `main.tex` (16 of
  them in the abstract): 113 keep their old anchor, which is printed word for word once in `main.tex`; 47 have a new anchor.
  149 rows have no location: 94 are values that `main.tex` does not print (Table S10 cells, the removed supplementary listing
  and outline box), 19 are printed more than once without a clear match, 36 are small counts. Their values are still re-read
  from the data.
- Done other than asked: the instructions re-anchor only distinctive values. The script also keeps a location when the old
  anchor has three or more words, holds the value as a whole token and is printed word for word exactly once (case 1 in the
  script's first lines). Such a match cannot be a coincidence of small numbers, which is what the rule guards against. New
  anchors are written for distinctive values only. Rows that checked the same place of the outline from two sources may share a
  location; rows from different places of the outline never do.

### Layout after viewing every page
- All 31 pages of `main.pdf` and all 28 pages of `supplement.pdf` of the worker's build were viewed as page images. Two
  defects were found and fixed, and the changed pages viewed again: (1) "Additional files" was printed between Figure 1 and
  Figure 2, because the figures floated past it; `main.tex` now loads `placeins` and has `\FloatBarrier` before that section,
  so the PDF runs references, Figures 1 to 4, Table 1, Additional files (32 pages). (2) The supplement had a page holding only
  the heading "Supplementary Figures"; the heading was removed (27 pages).
- The supplement's page numbers were 17 pt from the page edge; `footskip=20pt` moves them up.
- These edits change no printed text of the manuscript. The page counts in the Summary above (31 and 28) are those before
  these fixes.

### Not done or not tested
- The journal compiles with pdfLaTeX (TeX Live 2021). No working pdfLaTeX was available (the installed ones lack their format
  files), so both documents were built with tectonic only. `main.tex` uses the template class and the packages graphicx,
  booktabs, array, adjustbox, amsmath, amssymb and placeins.
- The build log of `main.tex` has "underfull" messages (most of them from the template's double-spaced page filling); they
  are reported by `build.py` as notes, not failures. There is no overfull box over 1 pt.
- Nothing was pushed. The five decisions of section 6 are open.

### Check results on the final tree
Run from the repository root on commit 268dd2c (the tree of this commit differs from it only in this file and
`paper/REPRODUCE.md`); last lines verbatim.

`python paper/tools/make_manuscript_ledger.py`
```
paper/manuscript_numbers.csv: 309 superseding rows (160 re-anchored, 130 not printed as a whole token or not distinctive, 18 printed more than once, no clear match, 1 spot kept by another meaning); 23 dependency copies
```

`python paper/manuscript/build.py`
```
main.pdf: 32 pages, 4 of 4 images embedded
supplement.pdf: 27 pages, 10 of 10 images embedded
note: main: 53 underfull boxes (not a failure)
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

`python -m pytest -q -p no:cacheprovider paper/tools`
```
135 passed in 18.44s
```

`python paper/tools/check_ledger.py`
```
paper/manuscript_numbers.csv: 332 values re-read, 0 pointers checked for the path only, 0 failures
ledger check: OK
```

`python paper/tools/accept_changes.py --check`
```
paper/outline_clean.tex: up to date
```

`python paper/manuscript/check_conversion.py`
```
== citations: 45 keys cited in main.tex, 45 in the outline's main text
== first mentions: Figure 1, Figure 2, Figure 3, Table 1, Figure 4; keywords: 5; placeholders: 4 present
== words (white-space split, commands removed): main text Background to Conclusions 5457, main-figure legends 309
conversion checks: OK (0 problems)
```

`python scripts/check_tests.py --base manuscript-bmc-base --src paper/tools -- paper/tools`
```
check_tests: OK (every changed --src line and branch is tested; no redundant new tests; base manuscript-bmc-base)
```

`python <independent check kept outside the repository>`
```
INFO abstract: 330 words by the check's own count
INFO abstract: 330 words by paper/tools/abstract_words.py
INFO numbers: 112 distinct values in main.tex, 115 in the outline's main text; other outline values not printed in main.tex (read by hand): ['2026', '8073', '8595']
INFO build: main.pdf: 32 pages, 4 of 4 images embedded
INFO build: supplement.pdf: 27 pages, 10 of 10 images embedded
INFO build: zip: paper/manuscript/build/wcd_bmc_manuscript_sources.zip (48 files)
INFO build: build: OK (0 problems, 4 notes)
INFO tests: 135 passed in 18.38s
0 failures
```

## Changes after the conversion

### Pass 31 (2026-11-11): standard tools read at one setting in the direct biology check

Review finding C-01; the first author chose "Re-read tools at one setting (Recommended)" (rule SI-121). Harmony, Scanorama and
sysVI are now read on each real task at their placement setting (the setting of `transfer_strength.csv`, 10 dimensions) and PCA
with 10 dimensions, instead of means over all their scored settings (7, 7, 6 and 2). No new fits. Full log:
`paper/pass31_changelog.md`; edits by `paper/tools/pass31_edits.py`; numbers in `paper/pass31_numbers.csv`.

- Methods: "baselines use every setting." becomes "Harmony, Scanorama and sysVI are read at their placement settings, and PCA
  with 10 dimensions."
- Results (Res-5): Harmony's mean purity difference from batch-conditioned plain scVI changes from $-0.141$ (averaged over its
  seven settings) to $-0.158$ (at its placement setting).
- Supplementary Table S10: new caption sentence; baseline rows lose the counts in parentheses; purity differences sysVI $-0.040$
  to $-0.039$, Harmony $-0.141$ to $-0.158$, Scanorama $-0.049$ to $-0.058$, PCA $-0.021$ to $-0.045$ (the other columns of
  these four rows also change; values in the change log).
- Supplementary Note 12 names the settings and gives both readings; Supplementary Note 10 records that the rows were changed
  after the all-settings means had been read.
- The same changes are in `paper/outline.tex` (tracked id P31) and `paper/outline_clean.tex`.
- Checks: `build: OK (0 problems, 4 notes)`; `conversion checks: OK (0 problems)` (no new or missing numbers beyond those of the
  base commit); `142 passed`; `check_tests: OK`. `ledger check: OK`, after five rows of
  `paper/pass24_numbers.csv` that re-read the regenerated `res5_biology.json` were pointed at the preserved earlier summary
  `paper/figure_data/res5_biology_all_settings.json` (no written value changed; see the change log).


### Pass 32: shorter text, same content

Request of the first author: reduce the length, cut fluff not content, shorter sentences. Main text (Background to Conclusions) 5,358 -> 5,155 words (-3.8%); mean sentence length 32.3 -> 22.1 words; abstract 330 -> 329; figure legends 309 -> 305; supplement prose (thirteen notes and the figure captions) 6,252 -> 6,173 (-1.3%). Every part keeps its numbers, number words, negations, formulas, citations and pointers; table captions, the paragraph on large language models, the Declarations and the working outline are unchanged. An independent reviewer compared all 63 changed paragraphs (no major finding; 15 of 18 minor ones taken up). Per-part counts, kinds of cut, the repeats left for the first author and the check results are in `paper/pass32_changelog.md`.

After delivery (first author, 2026-11-11; rule SI-122): the manuscript no longer declares the comparison or its checks "exploratory" (seven uses in `main.tex`, two in Supplementary Notes 10 and 12); the facts those sentences introduced stay. Detail in section (g) of `paper/pass32_changelog.md`.


### Pass 33: narrative rewrite of the main text

Request of the first author (2026-11-11): the text read as a list of single-line statements and provenance; rewrite it as a narrative paper in the style of the author's original paper. `main.tex` only; the supplement is unchanged.

- Background rebuilt as an argument: batch effects and the balance of mixing against biology; how decoder conditioning and adversarial deconfounding work; the four families of penalty and the reasoning behind each (JS discriminator and its weak gradients, Wasserstein critic, MMD and OT), with the published methods grouped by what they align to; the risk of alignment under unequal cell-type proportions; the gap ("to our knowledge"); "In this work, we ...".
- Methods: every subsection opens with its purpose; scVI and the penalties explained with five display equations; the strength sweep and matched batch removal given as four plain steps; minor settings, fit counts and provenance replaced by pointers to the supplement.
- Results in four subsections whose titles state the finding, each with its purpose, a link to its Methods subsection and what it means; the replication is one paragraph (rule SI-115). The subsections "Completed fits and matched batch removal" and "Collapse rate", Table 1 and the citation `clopper1934use` are removed; the main text no longer mentions the collapse rate or the numbers of fits.
- Discussion organised by the three findings with run-in headings, possible readings marked as such; Limitations in three paragraphs with one statement that analysis choices followed the sweep scores (Supplementary Note 10); Conclusions; List of abbreviations updated.
- Figures 1 to 4 are `[H]` floats after the paragraph that first cites them (`\usepackage{float}`); legends lead with what the figure shows.
- Tools: `check_conversion.py` expects first mentions Figure 1 to Figure 4 and allows only `clopper1934use` to be missing from the cited keys; `build.py` no longer copies `table1.tex`; `paper/manuscript_numbers.csv` rewritten.
- Words, Background to Conclusions, 5,233 -> 5,132; numerals 234 -> 106. Statements and numbers that left the main text and are not in the supplement: `paper/pass33_displaced.md`. Full log, including the interpretive statements added and their support: `paper/pass33_changelog.md`.
- Checks: `ledger check: OK`; `conversion checks: OK (0 problems)`; abstract 326 words (348 after the review fixes listed below); `142 passed`; `build: OK (0 problems, 8 notes)`, four of the notes new (`Object @figure.N already defined`, explained in the change log).

After the rewrite (same pass): the collapse rate was removed from Additional file 1 (Supplementary Notes 5, 7 and 10; Supplementary Table S8 keeps hypervolume and non-dominated strengths), the statements that left the main text were placed in Supplementary Notes 6, 7, 10 and 12, and the 17 findings of an independent fact review were taken up. Rules SI-123 to SI-125. Detail in `paper/pass33_changelog.md`.


### Pass 34: first author's annotations

Request of the first author (2026-11-11): 15 annotations on the Pass 33 PDF. Base commit `3e076f9`.

- Abstract: Background opens with the task of batch correction; Results give what was compared and four findings (109 words, one numeral); Conclusions state the two main findings. 260 words. After the fact review below: Results part 129 words, abstract 289 words.
- Methods: the scVI loss is a display equation with its two terms explained, before Figure 1 (whose legend cites it); the critic estimate, the encoder's average over active heads and each critic's target set (reference batch and its choice, pooled other batches, Wasserstein-2 barycenter with its equation) are written out with what each stands for; the MMD estimator and the Sinkhorn divergence are written out; the ten strengths are listed; step four compares biology at $b^*$ (ranks in the supplement). Removed: the selection-score weight and scaling sentences (one sentence and a pointer to Supplementary Note 3 remain), the W1 smoothing clause, the subsections "Replication on new seeds" and "Placement against plain scVI and standard tools" (comparison methods now named and cited in the Background; the setting rule is one sentence in the Results).
- Figures: Figure 2 is the methods figure for the matched level (`figS9.png`, `figS9.py` now draws $b_0$, $b_{\mathrm{common}}$ and $b^*$ halfway); Figure 3 is `figS7.png`; Figure 4 `fig3.png`; Figure 5 `fig4.png`; the ranking figure `fig2.png` is Supplementary Figure S7; Supplementary Figure S9 is removed. Each main figure is `[H]` after its first citing paragraph, with a comment naming its script.
- Results: four subsections titled by finding; the first reports the size of the differences at $b^*$ and how far biology at $b^*$ lies from plain scVI's, not mean ranks; the replication is one clause; the placement subsection gives the pattern by task from Supplementary Table S14. Discussion and Conclusions are organised around two findings: the penalties were interchangeable at equal batch removal, and no penalty gave a consistent gain over batch-conditioned plain scVI. No mean ranks, "best mean rank", "led" or "leading" in the main text.
- Supplement: Supplementary Note 6 takes the first-place stability and the leaders under scaling; Note 8 states the scvi-tools adversary's single setting; Note 7 and the Figure S6 legend point to the new main figure numbers; title page lists Figures S1 to S8.
- Ledger `paper/pass34_numbers.csv` (30 rows); `res3_curve_numbers.py` adds three keys; `test_figS9.py` and `test_res3_curve_numbers.py` extended; `check_conversion.py` expects Figures 1 to 5.
- Checks: `ledger check: OK`; `conversion checks: OK (0 problems)`; `142 passed`; `build: OK (0 problems, 9 notes)`. Detail in `paper/pass34_changelog.md`.

After an independent fact review (same pass): the text now says the gain over batch-conditioned plain scVI depends on the task and not on the penalty, and that the penalties keep similar biology at equal batch removal (not "interchangeable"); the exception on the small ATAC task, the order of the penalties (partly reproduced), the four task families, the placement rule, the pointer to Table S6 and Figure S7 and the Figure 2 legend were corrected. Ledger rows and `res3_curve_numbers.py` keys added. Detail in `paper/pass34_changelog.md`, section "After the independent fact review".

Lead check of the review fixes (same pass): the largest loss of biology on the small ATAC task with the batch-conditioned decoder is 0.080, not 0.081 (text and ledger row `P34_N01b` corrected). Rules SI-126 to SI-131 added to `CONSTRAINTS.md` for the first author's annotations.


### Pass 35 (2026-11-12): the missing Scanorama fit added

The one missing baseline fit, Scanorama with 80 neighbours on ATAC large, was made on 2026-11-11 with Scanorama's embedding-only call (fit code 65c9beb; the gene-expression correction step, which does not feed the embedding, had exceeded a 32-bit index limit; the same call reproduced two saved Scanorama embeddings bit for bit) and scored with the scorer of the other baselines. The sweep analysis and the direct biology check were repeated with this row added (`$D/sweep_analysis_final_20261112`, `$D/biology_check_20261112_scanorama_l80`). Base commit `6c18b74`.

- Main text: unchanged. Its Scanorama statements still hold (Scanorama scores below batch-conditioned plain scVI on all six real tasks at its transferred setting, now 80 neighbours on lung and ATAC large).
- Supplement: Note 8 says all 448 planned baseline fits were scored and how the 80-neighbour fit was made (the missing-fit sentences are gone, also from Note 10); Note 11 gives all 448 baseline fits and 784 fits in the biology check; Note 12 gives 784 fits, Scanorama's settings by task and its purity differences $-0.050$ (every setting) and $-0.059$ (one setting); Tables S2, S4, S5 and S7 regenerated, Table S14 (Scanorama on lung 0.600, ATAC large 0.511) and the Scanorama row of Table S10 ($-0.059$, 0.389, $-0.010$) edited, their missing-fit caption sentences removed, and "exploratory" removed from the Table S10 caption (rule SI-122).
- Figure 5 (`fig4.png`) redrawn; no other figure changed.
- `check_conversion.py` check 2 now requires only the lines that still hold (Table S10 equal to the outline's float except its caption and Scanorama row).
- Data copies made by `paper/figure_scripts/copy_sweep_tables.py`; earlier copies that tests or ledger rows pin are kept in `paper/figure_data/before_scanorama_l80/`. Ledger `paper/pass35_numbers.csv` (42 rows). Full log, the table of every changed number and the tests changed: `paper/pass35_changelog.md`.
- Checks: `ledger check: OK`; `conversion checks: OK (0 problems)`; `145 passed`; `check_tests: OK`; `build: OK (0 problems, 9 notes)`.

Lead's checks of Pass 35: acceptance script passed (58 items); `label_transfer_types.csv` recomputed unchanged; the `figS9` lines of `paper/figures/MANIFEST.sha256` rewritten. Detail in `paper/pass35_changelog.md`, section 7.

### Pass 36 (2026-11-12): where the gain over batch-conditioned plain scVI comes from

Text changed in commit `0b00ea4` (base `d55b524`): one abstract sentence replaced (the penalties almost always removed more batch signal than batch-conditioned plain scVI; whether the combined score rose depended on how much biology each task lost) and two sentences added to the last Results subsection (batch score above plain scVI's in 33 of the 36 combinations of task and penalty, all three exceptions on pancreas; biology score above it in only 14; the selection score rose where the extra batch removal cost little biology and fell where it cost more). This pass added no change to the text.

- New: `paper/tools/placement_components.py` and its test, `paper/figure_data/placement_components.json` (33 and 14 of 36 computed from `transfer_strength.csv` and `curves.csv`; the script checks 0.4 x batch difference + 0.6 x biology difference against `S_minus_plain_scvi`), ledger `paper/pass36_numbers.csv` (8 rows; `LEDGERS` in `check_ledger.py` updated), `paper/pass36_changelog.md`. All values agree with the text.
- Checks: `ledger check: OK`; `conversion checks: OK (0 problems)`; abstract 304 words; `146 passed`; `check_tests: OK`; `build: OK (0 problems, 9 notes)`. Detail: `paper/pass36_changelog.md`.

### Pass 37 (2026-11-12): a main figure for downstream biology

The first author's note on the Results subsection "Downstream biology changes little near matched removal" was "this needs a figure". Base `9240c1f`.

- New Figure 5 (`fig_downstream.png`, `paper/figure_scripts/fig_downstream.py`): (a) label-transfer macro F1, (b) neighbourhood purity, (c) rare-cell-type purity, (d) marker-gene overlap, each as the difference from plain scVI; penalties by decoder (filled, open), one dot per real task, black tick = the median (a) or mean (b--d) the text uses; standard tools in grey in (b--d). The script checks its means against `res5_biology.json` (Table S10) and its medians against `figS3_values.csv`; plotted values in `paper/figure_data/fig_downstream_points.csv`.
- Main text: the float after the first paragraph of that subsection; "Figure 5a" and "Figure 5b--d" cited there (Supplementary Figure S3 kept for the per-cell-type view). The placement figure (`fig4.png`) is now Figure 6 (two citations and its label). No number or other wording changed.
- Supplementary Figure S3 keeps only its per-cell-type panel (its macro-F1 panels are Figure 5a, rule SI-115); legend rewritten.
- `check_conversion.py` expects Figures 1 to 6; rule SI-131 has a dated note with the new figure list.
- Checks: `ledger check: OK`; `conversion checks: OK (0 problems)`; `148 passed`; `check_tests: OK`; `build: OK (0 problems, 10 notes)`, main.pdf 6 of 6 images. Detail, with the renumbering list: `paper/pass37_changelog.md`.

## Pass 38 (2026-11-13): figures at the top of their subsections; title in title case

Each main figure now sits directly under the heading of its subsection (blocks and prose unchanged); title and running title in title case (main text, supplement title page, reviewer response). Rules: SI-125 dated note, new SI-132. Detail in `paper/pass38_changelog.md`.

## Pass 39 (2026-11-16): first author's rewritten Background; a main figure of the selection scores

Base `917ea33`. First commit: the first author's draft of main.tex (Background rewritten except its last sentence; `\usepackage{todonotes}` added), committed as received. Second commit:

- New Figure 6 (`fig_scores.png`, `paper/figure_scripts/fig_scores.py`): selection score of plain scVI, the six penalties and the standard tools on each real task at the transferred strength or setting (the values of Supplementary Tables S14 and S7), coloured by the difference from plain scVI; (a) batch-conditioned decoder with the tools, (b) unconditioned decoder. Points in `paper/figure_data/fig_scores_points.csv`; test `paper/tools/test_fig_scores.py` (also checks the counts the Results text states).
- Main text: the float sits at the top of the last Results subsection, above the placement figure, which is now Figure 7 (label `fig:placement`; its legend now points to Figure 6 for the selection scores); the Figure 6 legend does not cite Figure 7, so that the main figures are first cited in order. Citations added or changed in that subsection: Figure 6a (twice), Figure 6b, Figure 7. No number or other wording changed.
- Placement: Figure 6 sits under the subsection heading; Figure 7 sits after the subsection's first paragraph, which first cites it, because both figures with their legends do not fit on one page (tested down to 0.75 of the text width) and stacking them left a near half-page gap under the heading.
- `check_conversion.py` expects Figures 1 to 7; rule SI-131 has a dated note with the new figure list.


## Pass 40 (2026-11-16): main figures in the tuned frame
All seven main figures were redrawn or re-read at the strength tuned on each task, scANVI was dropped, default-size Harmony,
Scanorama and PCA 50 were added, the b* figure was split (Figure 3 b* dots with seed bars; Figure 4a,b strongest settings),
Figure 7 gained a median summary panel and Figure 1 is the new schematic. Captions updated; text, abstract and Supplementary
Tables S7, S10, S14, S15 follow in the next pass. Details and check results: paper/pass40_changelog.md.


## Pass 41a (2026-11-18): Discussion, comparison with earlier studies
Three paragraphs added to the Discussion before Limitations: agreement with earlier studies (scVI as a strong default,
alignment terms raise batch removal, strong alignment costs biology, the batch-biology trade-off), what earlier studies did not
test (each penalty family used before but never compared on a fixed backbone with tuned strength), and differences from
earlier studies (Scanorama and Harmony rank lower here than in scIB and Tran et al.; scores averaged without per-task
rescaling, as the scib-metrics default). No numbers added. Five references added to paper/refs.bib: song2023benchmarking,
kassab2026hyperparameter, zhai2026integraterigor, hu2022versatile, scibmetrics. The rest of the Discussion still has the
Pass 40 framing (b*, plain scVI, scANVI) and is rewritten in the edit pass. Build: same four overfull boxes at main.tex line 41
as Pass 40 (the author's draft sentence with a todo note); ledger check OK; 152 tests pass.

## Pass 42 (2026-11-18): five main figures ported into scripts (branch redraft-figures, from manuscript-bmc 70d1e04)
The five approved main-figure drafts are now committed scripts in paper/figure_scripts that read only paper/figure_data: Figure 1 fig1.py
(schematic), Figure 2 fig2_methods.py (also writes table1_tuned.csv and fig2_tuned_points.csv), Figure 3 fig_scores.py (2 x 2 scores),
Figure 4 fig4.py (batch against biology, median panel and six task panels), Figure 5 fig5_strong.py (reach and cost of strong settings;
writes fig5_strong_points.csv). make_figures.sh runs them; rerunning it after new fits regenerates every figure and table. The scripts
stop on a missing task, a missing method or a NaN. The names on the figures are conditioned scVI, unconditioned scVI and JS discriminator
(figcommon ARM_LABEL). The two gain panels of Figure 3 (a, c) share one y-scale; this is the only difference from the approved draft.
Removed (git history only): fig3.py, fig6.py, fig_downstream.py with their images, tests and points files. paper/manuscript/main.tex and
supplement.tex were not edited: main.tex still cites figures/fig3.png and figures/fig_downstream.png, which no longer exist, and the old
figure order and legends, until the text pass. fig2.py and fig2.png (ranks at b*) are kept because the supplement includes them.
Check results: derived tables equal the draft tables (maximum absolute difference 0); Figures 1, 2, 4 and 5 are pixel-identical to the
drafts; paper tools tests pass; ledger check OK.

## Pass 43 (2026-11-18): text redrafted around the five new main figures

Branch `redraft-text`, on top of `redraft-figures` (4c2ee8d). Form of the text only; no result was recomputed. Every number in
the new text is a row of `paper/pass41_numbers.csv` (113 rows) that reads it from a committed data file.

- **New data files** (from committed scripts): `figure_data/tuned_gain_seed_noise.csv` and `tuned_pairwise_penalty_gaps.csv`
  (`tools/seed_noise_tuned.py`: 33/36 gains above zero, median +0.015, 20/36 beyond 2 SE, 0/36 below -2 SE; 75/90 penalty
  differences within 2 SE) and `figure_data/fig5_reach_check.csv` (`tools/fig5_reach_check.py`, with a test: which penalties reach
  the shared strong level, and who loses least biology there).
- **Abstract, Background end, Conclusions:** rewritten to the six findings. The stray fragment after the last Background
  paragraph and the sentence "We find ... differ mainly at strong settings" were replaced. The user's own sentence with the
  `\todo` about pooled and barycenter targets is unchanged.
- **Methods:** JS discriminator (non-saturating GAN generator loss for two batches; three differences from the scvi-tools
  adversary); reference batch chosen from labels (annotation-tool sentence); new subsections Data and tasks (count-only design),
  Scores and comparison methods (unscaled means as in scib-metrics; scANVI as label-aware comparator), Choosing the penalty strength
  (Figure 2 and Table 1), Seed noise. Removed: matched level b*, trade-off curves and Pareto frontiers, downstream checks.
- **Results:** six subsections, one per finding, with Figure 3 under the first, Figure 4 under the fourth and Figure 5 under the
  sixth. Removed: b*, first crossing, hypervolume cap, downstream checks, placement and transfer readings, the word "unfair".
- **Discussion and Limitations:** the three Pass 41a paragraphs are kept and made consistent; Limitations lose the b* items and gain
  the label-based reference batch and the selection of strength on the scored fits.
- **Supplement:** Supplementary Figure S7 (ranks at b*) removed; Note 8, Table S4 and Table S15 call the default-size tool runs
  "default-size settings", not "sensitivity".
- **Ledger:** rows of earlier ledgers whose sentence was removed lost their `location` (value still re-read), the convention of
  MS-0128; `pass41_numbers.csv` is registered in `check_ledger.py`.
- **Placeholders (todo notes):** one "refresh after count-only refit" per paragraph that rests on as-distributed files; seed
  sensitivity numbers for the pooled critic on lung; scANVI is not drawn in Figure 3; JS classifier depth.
- **Build:** each `\todo` produces four overfull-box warnings in this class (the baseline has four, from the user's sentence), so
  `build.py` reports FAIL; the sources zip was built by hand from the bundle and compiled in an empty folder. Table 1 uses
  `[!htbp]` because `[H]` fails for tables in `sn-jnl`.
- **Left for later:** b* material in Supplementary Notes 4 to 7, 9, 10 and 13, Tables S6, S8, S9, S11, S12, Figures S1, S2, S5, S6
  and S8; transfer-rule wording in Notes 7 and 8 and Tables S7 and S14; Table S1 (batches) after the refit; Figure 1 caption still
  says "plain scVI" (user's edit); supplement figure numbering has a gap at S7.

## Pass 43: supplement without b*, the downstream check and the transferred-strength placement
Branch `redraft-text`. Supplement sources only; `main.tex` changes are pointer numbers and the Additional file 1 description.
- Deleted: Notes 5 (matched batch removal), 9 (label transfer), 12 (direct biology check), 13 (replication); Tables S6, S8, S9, S10, S11 (in Note 9), S12; Figures S1, S2, S3, S6, S8 (PNG and PDF); also the unused PNG and PDF of figS7 and figS9.
- Rewritten without b*: Note 2 (input pilots: the choice stays, the biology differences at b* are removed), Note 4 (sweep only), Note 6 old numbering 6 (keeps only the scaling variants), Note 7 old (strong settings; hypervolume, non-dominated shares and transferred strengths removed; tuned strengths defined), Note 8 old (baselines tuned like the penalties), Note 10 old (pilot criteria, Scanorama grid, literature search), Note 11 old (run counts without replication), Figure S5 caption.
- Tables S7 and S14 (old numbering) now give the selection score at each task's tuned strength (the values of Figure 3, checked by `check_fig_scores`), generated by `make_supp_tables.py`.
- Renumbering, old to new. Notes: 6 to 5, 7 to 6, 8 to 7, 10 to 8, 11 to 9 (1 to 4 unchanged). Tables: S4 to S3, S5 to S4, S7 to S5, S13 to S6, S14 to S7, S15 to S8 (S1, S2 unchanged). Figures: S4a to S1a, S4b to S1b, S5 to S2. Figure files keep their names (figS4a, figS4b, figS5).
- Ledger: rows of deleted or rewritten sentences removed (and the rows they superseded); `pass43_numbers.csv` adds one row per table cell of Tables S5, S7 and S8.
- Tests: removed the tests of deleted outputs (Table S9 and replication scripts, Table S10 check, pass 12 reproduction case, supp-analysis generator) and rewrote `test_supp.py`.
- Not regenerated: figS4a, figS4b and figS5 (data not on this machine); they still show the old label 'discriminator', and the S4 legends 'plain scVI'. Figure S2 (file figS5) still ranks the penalties at the matched batch level, but main.tex cites it for the order of the penalties: decision for the first author.

## Pass 45: replication across training seeds and simulated tasks
- Supplementary Note 10 reports agreement at the replicated strengths and the change in score at tuned strengths (Tables S10 and S11). Supplementary Note 11 reports the simulated tasks separately at tuned strengths (Table S12).
- Updated the manuscript and supplement cross-references, the replication fit counts, the number ledger and the rebuild commands. Tables S10 to S12 now print differences that round to zero without a sign.

## Pass 46 (2026-11-26): count-only refit

- Updated the four RNA tasks, tuned comparisons, seed checks and scaling results. The Limitations give the sensitivity to dropping isolated-label metrics.
- Supplementary Note 12 and Tables S13 and S14 describe the RNA subsets, training epochs and ATAC peak-matrix check.
- Marked the original-strength replication in Limitations, Note 10 and Tables S10 and S11 with \todo. The existing marks on critic targets and scANVI in Figure 3 remain.
- Lead review: the warm-up sentence of the Limitations now says three shorter tasks (immune, human-mouse immune and large ATAC run for fewer than 400 epochs after the refit; lung now runs 400). Open, not caused by the refit: the Additional file description and the supplement title still list Supplementary Figure S2, while paper/supp/figures.tex includes only S1a and S1b.
- Removed the repeated five-or-six task sentence, and corrected the Additional file description and supplement title to list only Supplementary Figures S1a and S1b.
- Both PDFs compiled. The build check failed only on 24 overfull boxes in the three marked main-text paragraphs. Other main-document warnings concerned underfull boxes, duplicate PDF destinations for figures and Table 1, and missing BibTeX fields for cuturi2013sinkhorn, goodfellow2014generative, gulrajani2017improved and scibmetrics.

## Pass 48: main-text publication polish

- Opened the abstract with the batch-correction problem and defined conditioned and unconditioned scVI before reporting their scores.
- Revised the Background account of adversarial deconfounding and explained the reference, pooled and barycenter targets in the authors' comparison.
- Introduced the scVI loss before Figure 1 and connected the Methods definitions to the choices they govern, including strength selection and the treatment of seed noise.
- Reorganised Results around the comparison on each task. Consolidated repeated readings of tool scores, tuned strengths and uncertainty.
- Revised the five figure legends and the Table 1 caption. The reason three penalties do not reach the shared level stays with the result.
- Replaced bold Discussion headings with topic sentences. Kept the evidence on label use, metric sensitivity and the limits of the original-strength replication.
- Updated the abbreviation list and the number ledger. Pass 48 supplies 88 replacement anchors and retires three duplicate numerical statements.
- Pass 48c: figures moved back directly under their subsection headings, as the first author asked in Pass 38

### Fact-review fixes (Pass 48b)

- Restored the selection score as the outcome for tuning and comparing methods. Distinguished its gain from the increase in batch score and identified the four penalty families.
- Explained how the batch-score gains identify three penalties for strong removal, how fitted strengths qualify for the biology comparison and when the two critics reverse order.
- Clarified the published target designs, the shared scvi-tools model, the scope of the training settings and embedding checks, and how scANVI and reference selection use labels.
- Qualified the small ATAC finding by biology score, connected the batch-removal result to scIB-E and restored the practical implication for choosing penalty strength.
- Corrected the Table 1 and figure captions, restored small counts in words, and updated the number anchors and pointers to Methods and Supplementary Notes 3 and 10.

## Pass 49: supplement publication polish

- Revised Supplementary Notes 1–9, 11 and 12 to connect the model definitions, training decisions and score comparisons. Matched model, decoder and metric names to the main text.
- Rewrote the standardised-latent pilot in three paragraphs covering the matched original fits, the decision about count-only refits and the treatment of collapsed or degenerate fits.
- Clarified which embeddings enter the reported results, which methods enter the scaling check and how the ATAC peak-matrix check relates to the gene-activity scores.
- Revised Tables S1–S9 and S12–S14 and both figure captions. Moved explanations of task families and shared baseline fits into the notes. Restored grid, decoder and tuning details needed to read individual tables.
- Removed working paths and an obsolete figure-number comment. Corrected pointers to the conditioned comparison, simulation batch scores and empty metric panels.
- Re-anchored the printed values and marked one historical ledger input as a dependency. The review record identifies the open reference-batch question and the two image legends awaiting the figure editor.

## Pass 50: main text cut to the Nature Methods limit

- Cut the main text (Background, Results, Discussion with Limitations, Conclusions) from 3,610 to 2,981 words as counted by paper/tools/nm_main_words.py; Methods, abstract, figures, Table 1, headings and the two author notes are unchanged.
- Background: tightened the literature paragraphs, merged the two closing paragraphs into one "In this work" paragraph that keeps the reference, pooled and barycenter targets, and shortened its preview of the findings to one sentence.
- Results: wording only. Removed the sentence that restated per-penalty task counts already given in words and in Figure 3, and shortened the seed-omission paragraph without dropping any value.
- Discussion: removed repeats of Results findings (Harmony and scANVI counts, the sysVI study's merging of cell types already described in the Background, the omitted penalty families of scIB-E), and split long sentences.
- Limitations: replaced the Scanorama and Harmony counts after rescaling with a pointer to Supplementary Note 5, which prints them; kept the sentence that analysis choices followed the sweep scores (Supplementary Note 10) and every rule (b) value.
- Conclusions: removed the repeated pooled-versus-reference reversal (still in Results and Discussion) and the scANVI result (still in Results). Number ledger: 16 values re-anchored in paper/pass50_numbers.csv and 11 rows whose value is no longer printed retired in paper/pass46_retired.csv (details in pass50_notes.md).
