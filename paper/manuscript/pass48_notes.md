# Pass 48 editorial notes

The comparison is with the manuscript at `ca2754a`. Line numbers below refer to the revised `paper/manuscript/main.tex`.

## Edits by section

| Section | Category | Change and reason |
| --- | --- | --- |
| Abstract | Style, repetition removed | Opens with the need to preserve biological differences across processing batches. Defines the two decoder settings together. One comparison clause introduces the penalties and tools. The findings retain the primary gain, between-seed uncertainty, unconditioned comparison and qualification on strong removal. |
| Background | Error fixed, sentence split | Corrected the duplicated words and the malformed description of network-based alignment. Distinguished what the adversary predicts from what the encoder learns. Linked the examples from earlier studies to their target, loss or use of labels. The study paragraph explains what each Wasserstein critic uses as its target and resolves the pooled/barycenter note. |
| Methods, study design and alignment penalties | Style, sentence split | Introduced the comparison before the diagram and defined the reconstruction and prior terms before its legend refers to the loss. Separated the discriminator input and weight from the critic score and target. Explained how reference selection uses labels and how the barycenter averages the batch distributions. |
| Methods, data and scoring | Style, repetition removed | Grouped exclusions and repairs with the corresponding cell and batch counts. Distinguished the batch score, biology score and selection score, with the lung exception beside the biology metrics. Identified the label-aware comparator and the settings varied for the other tools. |
| Methods, strength and seed noise | Style, sentence split | Explained why the units of the penalties require separate strength choices. Kept the distinction between the best score on the fitted grid and an independent evaluation. Defined seed noise for both comparisons that use it. |
| Results, conditioned scVI and tuned penalties | Style, repetition removed | Opened with the comparison and closed with what it implies. Distinguished the task count for each tool from the gain for each penalty. Gave the gain, uncertainty and small ATAC exception together and retained the caution about the labels used to score scANVI. |
| Results, score components and decoder conditioning | Style, sentence split | Paired each tool's batch and biology changes. Distinguished the result for unconditioned scVI from the result of adding a penalty to that model. |
| Results, strong batch removal | Style, sentence split | Defined the shared level before comparing biology and identified the fitted strengths eligible for that comparison. Paired each omitted seed with its own strength changes and median biology changes so the reader can follow the reversal between critics. |
| Figures and Table 1 | Caption rule | Described the inputs and dashed arrow in the model, the tuning marks, scores and axes, the reference lines and the task-level dots and medians. Figure 3 distinguishes the two decoder settings from the tool results shared between panels. Figure 5b describes the plotted penalties. Table 1 identifies the baseline row and the seed means. |
| Discussion | Style, repetition removed | Replaced the bold headings with ordinary paragraphs. Opened with the practical consequence of conditioning and tuning, then compared the findings with published benchmarks, controlled comparisons and imbalance studies. Kept the uncertainty about mechanism and about why the tool comparisons differ. |
| Limitations | Style, repetition removed | Distinguished task relatedness, choice of architecture, seed uncertainty, score scaling and rule (b). Retained the limitations of curated labels, scoring on training cells, fixed settings, scalarisation and the count-only RNA refit. Kept the original replication note and the sentences identifying the strengths it covers. |
| Conclusions and abbreviations | Style | Kept the conditional advice for tuned and strong settings, the label-aware comparison and the limit on generalisation to independent data. Matched the glossary to terms used in the manuscript, including ZINB and the expansion of MINE. Published software and protocol names retain their identifying names. |

## Where repeated information remains

- The abstract's separate statement that conditioned scVI receives the batch label now sits in its definition in Abstract Background. The questions about adding a penalty, choosing one and replacing conditioning are answered in Abstract Results.
- The two Background statements about holding scVI fixed are combined in the paragraph beginning “In this work”. The Methods give the common architecture and loss. The repeated statement of the purpose of batch correction is combined with the risk of under- and over-correction in the opening paragraph.
- The reference, pooled and barycenter paragraphs in Alignment penalties each explain the target once. The common comparison with the remaining cells is stated for the pooled critic and applied in the MMD and Sinkhorn equations.
- The selection-score formula formerly printed in both Methods and Figure 3 remains in Figure 3. Methods defines the weighted mean and points to Supplementary Note 3. The explanation of raw versus rescaled metrics remains in Discussion and the scaling result in Limitations.
- The rule for tuning comparison tools formerly appeared in two Methods passages and again in Results. Choosing the penalty strength defines the rule for penalties. Conditioned scVI is a strong default applies it to the tools, distinguishes fixed settings and cites Supplementary Notes 7 and 8.
- The Figure 2 caption's pointer to the values in Table 1 now accompanies the first use of the tuned strength in Methods. The table still identifies the task in the figure.
- The all-but-one comparison, the exception for MMD and the repeated list of tasks on which every penalty improved are consolidated in Adding a penalty gives a small, consistent gain. The gains on all tasks other than small ATAC follow directly from the one exception. The denominator for the uncertainty comparison is the same set of 36 cases reported in that subsection.
- The number of pairs tested and the small detectable difference are each given once with their denominators or standard error in The choice of penalty makes no difference at tuned strengths. The Discussion gives the implication for distinguishing penalties.
- The three strength values formerly repeated with the small ATAC biology losses remain in Table 1 in Choosing the penalty strength. The gain is extra batch removal at little cost to biology names the affected penalties and points to that table.
- The tool counts restated in Penalties do not replace the batch label remain in Conditioned scVI is a strong default and Figure 3. The same grey bars appear in both count panels. The decoder subsection reports the comparison that changes when the label is withheld.
- The reason MMD, Sinkhorn and the barycenter critic are absent from Figure 5b remains in Strong batch removal is reached by three penalties, at different costs in biology. The caption defines the plotted score. The Results give each seed's identity once with the corresponding readings.
- The repeated Discussion accounts of Harmony versus conditioned scVI are combined with the published benchmark comparison. The median biology loss, the exception on small ATAC and the seed-dependent difference between critics remain in their respective Results subsections. Conclusions keeps the user-facing implications.
- The cell and batch counts, change in epochs and scope of the ATAC and simulated fits formerly repeated at the end of Limitations remain in Data and tasks. The number of defined lung metrics remains in Scores and comparison methods. Limitations retains the restriction to Drop-seq and its effect on the biology score. The reference-label source remains in Alignment penalties and its consequence for scoring in Limitations.

## Numbers and editorial constraints

- At line 240, the median difference of `$-0.021$` is a **selection score** difference. The note on old ledger row `P46_052` calls it a biology score difference, but its selector reads `S_minus_conditioned_scvi`. The number, sign and source agree with the reported comparison.
- At line 278, the five new seeds apply to 20 strengths chosen on the original fits. The count-only refit moved 32 of the 48 RNA tuned strengths. The replication remains an open author note. The scANVI figure note remains at line 208.
- Several old full-paragraph anchors contained the recorded digit in a citation key, another count or a score. For example, the counts for the two tools that improved on two tasks had pointed into the Background. Their replacements now point to the tool comparisons at line 206. The eight small differences outside the small ATAC task now point to line 220. No source, selector, format or written value changed.
- The three append-only retirements cover a repeated strength (`P41_092`, Table 1), the repeated Methods score formula (`P46_016`, Figure 3) and the repeated gain denominator (`P46_027`, Adding a penalty gives a small, consistent gain). The remaining 88 changed anchors have numbered replacements in `paper/pass48_numbers.csv`.
- The ten individual grid values requested by SI-127 include values absent from the original main text. Listing them would add numbers. Choosing the penalty strength retains the grid spacing and cites Supplementary Note 4, which lists every value.
- SI-124 generally places seed identifiers in the supplement. The identifiers in the leave-one-seed-out result are protected numbers in this pass and are needed to associate each change with its original seed. Likewise, the protected selection-score weights remain in Figure 3. The numerical sensitivity results unique to Limitations stay there under the section-preservation rule.
- The two author notes, the language-model disclosure and the front and end matter have explicit preservation requirements. The sentence-length limit was applied to editable prose. In a source count treating each mathematical expression as one unit and excluding the notes, disclosure and glossary, sentences averaged about 20 words and the longest had 39.

## Counts and verification

| Repository word count | Before | After |
| --- | ---: | ---: |
| Abstract | 338 | 294 |
| Background through Conclusions | 7,390 | 6,393 |
| Main legends, including the table caption counted by the conversion script | 725 | 633 |

The ledger check ended with `ledger check: OK`. Pytest returned 169 passes and the same 16 failing test IDs before and after editing. The conversion check reported exactly the same two failures against the old outline (cited set and literal first figure mentions). All 50 manuscript citation keys were retained.

The cached offline build produced a 36-page main PDF with all five images and an 18-page supplement with both images. The build returned failure for 20 overfull boxes, eight at line 208 and twelve at line 278, all in the two retained author notes. The baseline had 24 across three notes. Neither document had an undefined reference or citation.

A separate source comparison verified the protected LaTeX blocks, tabular body, figure commands, heading order, float placement by subsection, labels and reference targets. Every protected numeric value remains in the text, including signs, and the revised sections introduce no protected numeric values.
