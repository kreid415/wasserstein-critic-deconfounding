# Pass 49 supplement editing notes

The comparison is with the approved supplement at `6b22f84`. File and line references below identify the revised text. Table and figure numbers are the numbers printed in Additional file 1.

## Notes

| Supplementary note | Category | Edit and reason |
| --- | --- | --- |
| 1. Model and loss equations | Sentences joined, name, error fixed | Connected the posterior means to the penalty inputs, the critic heads to their targets and the Sinkhorn stopping and gradient rules to their equations. Defined scVI, ZINB, KL, JS, CE, MMD and OT at first use. The zero-strength statement covers scVI without a penalty with either decoder. The batch-label rule applies to the decoder design and the spectral-normalisation statement covers every network. The reference-batch counts now identify the data used. |
| 2. Training settings | Sentences joined, repetition removed, name | Grouped shared training settings, adversary updates and the two input pilots. Three paragraphs now cover the standardised-latent pilot. The first identifies the Figure 5a quantity and matches the pilot to the original fits by file, strength and seed. The second connects the decision rule fixed before the results to the medians and decision against refitting. The third keeps the collapse threshold, counts, degenerate fits, missing cell-cycle score and limits on interpretation together. The proposed explanation remains untested and leaves the MMD finding unexplained. |
| 3. Data preparation and scIB scores | Sentences joined, name, repetition removed, working trace removed | Distinguished distributed inputs from retained RNA cells. Placed the family restriction beside the task definitions. Defined the metric abbreviations where they enter the scores and identified the labels used for graph integration LISI. The degeneracy check names the embeddings behind the reported results and explains the two exclusions. Its figure reference prints as S1a. Removed the outline-number and image-filename comment. |
| 4. Penalty-strength sweep | Sentences joined, repetition removed | Grouped the common strengths and decoder-specific extensions, with the immune-only addition in its own sentence. A second paragraph gives original-run completion, the count-only RNA fits used for analysis and the pointer to replication strength selection. |
| 5. Sensitivity to metric scaling | Sentences joined, error fixed, working trace removed | Defined within-task scaling over the conditioned Figure 3 comparison. Fixed settings carry through both score calculations. Separate paragraphs give the penalty counts and the changes for the tools, retaining the limitation that scaled scores depend on the methods included. Removed the printed script path. |
| 6. Strong settings and selection scores | Sentences joined, error fixed | Named the barycenter critic in the lung comparison to distinguish it from the pooled critic on immune. Paired each decoder with its score table and connected the tuning rule to the qualification that the same fits supply the selected score. |
| 7. Baseline methods | Sentences joined, name, error fixed | Grouped supervision and decoder coverage, primary and default-size settings, and run completion. Expanded scANVI and PCA. The shared baseline fits explain repeated table rows. The large ATAC index limit explains the Scanorama call. The separate observation about the correction step and the bit-for-bit comparison justify using its embedding. |
| 8. Analysis choices and literature search | Sentences joined, repetition removed, name | Kept the timing of the pilot, grid, scaling and replication decisions explicit. The search has an italic run-in heading and a single qualified statement naming OpenAlex, arXiv and Europe PMC. |
| 9. Software, hardware and run counts | Sentences joined, repetition removed, name | Grouped package versions by use and kept the cross-computer check with its five-embedding limit. Distinguished original sweep and baseline coverage from the pilots, replication and refit. The four real RNA tasks and ATAC peak matrices account for all scored refit runs. |
| 11. Simulated tasks | Sentences joined, name, error fixed | Separated the two decoder comparisons from the label-use comparison. Used conditioned or unconditioned scVI where a single model is meant and the short penalty names introduced in Note 1. Named both scores on each simulation and paired the two sources for the statement about batch removal. Kept the rounding and three-seed qualifications. |
| 12. Count-only refit and ATAC peak-matrix check | Sentences joined, error fixed, working trace removed | Connected RNA batch removal or repair to the tables of distributed and retained inputs. Separated the peak-fit total from S14's comparison across two matrices, preserving the strength grid, seeds and both score comparisons. Removed the printed scores-file path. |

## Captions, moved statements and deleted repeats

| Caption | Category | Change and location of the underlying information |
| --- | --- | --- |
| Table S1 | Caption rule, error fixed | Defined the grouping variable, nested batches, feature counts and non-integer column for the original fits. The restriction on choosing settings between related tasks moved to Note 3, line 3. The family pointer now sits beside Family. The barcode-matching rule stays in the caption. Notes 3 and 12 distinguish retained or repaired inputs from the data as distributed. |
| Table S2 | Caption rule, error fixed | Identified the settings as those of the original fits. Parts A–C describe the backbone, methods and tasks. Part D lists the seeds and available fit counts for its three experiment groups. The loss and training pointers go to Notes 1 and 2 and baseline settings to S3. |
| Table S3 | Caption rule, name | Defined the primary grid, dimensions, fixed default-size settings and counts of planned and scored fits. Identified the penalties as the comparison for shared training features. Input describes the values read for those features. The generated missing-fit field describes the coverage of these rows. |
| Table S4 | Caption rule, repetition removed | Described the original grid coverage, scored and planned entries, and dash. Deleted the repeated sweep-completion result. Note 4, line 5 gives the original sweep and baseline totals and zero failures. Note 7, line 11 also records baseline completion. |
| Table S5 | Caption rule, repetition removed | Identified the unconditioned comparison, three-seed averaging, tuning rule and last column. The decoder's lack of a batch label is given in Note 1, line 16. The five named tool rows repeat S7. The explanation that both comparisons use the same fits is in Note 7, line 3. The caption identifies the absent adversary row and points to the decoder restriction in that paragraph. |
| Table S6 | Caption rule, name | Retained the abbreviations for the losses and the strength missing from the grid column. The caption and Note 4, line 3 both identify the three methods that additionally used 0.03 on immune with the batch-conditioned decoder. |
| Table S7 | Caption rule, error fixed | Defined the score, seed average, final count and both setting-selection rules. Named the primary and fixed settings and scANVI's use of labels. Notes 6 and 7 give the grids and tuning procedures, and S5 gives the unconditioned comparison. |
| Table S8 | Caption rule, repetition removed | Paired each default embedding size with its tool and distinguished a single tool run from the three-seed scVI mean. The settings are identified as fixed. Their exclusion from tuning is explicit in Note 7, line 9. S7 gives the comparison at 10 dimensions. |
| Table S9 | Caption rule, error fixed | Defined the task counts, unscaled selection score, within-task scaling and 15-method comparison in Figure 3a,b. Both columns use the same penalty and tool settings. The explicit consequence that no setting was re-chosen is in Note 5, line 3. |
| Table S12 | Caption rule, error fixed | Defined B, C, S, Gain and Strength, including the settings reported for the three tuned tools. Specified which scores average three seeds, scANVI's label use and the adversary row in Part A only. The reason for the absent Part B row is in Note 7, line 3. |
| Table S13 | Caption rule | Named the retained cell and batch counts with their original totals and identified the two epoch columns. Note 12, line 3 describes the refit. |
| Table S14 | Caption rule | Identified the two ATAC tasks, the two matrix types, the conditioned scVI row and the penalty strengths tuned on gene activity. Note 12, line 5 gives the design and the results. |
| Figure S1a | Caption rule, name | Described the row scale across task columns, unscaled metrics, three-seed means, log strength and conditioned scVI dotted line. Specified the coverage of cell-cycle, trajectory and lung isolated-label panels. The explanation for the lung gaps is in Note 3, line 23. |
| Figure S1b | Caption rule, name, repetition removed | Identified the unconditioned decoder and its dotted scVI line. The reference to S1a supplies the shared layout and metric definitions. |

Within Note 1, the number of batches present is defined at the barycenter equation, so it needs no separate definition afterwards. Note 2 now gives the Figure 5a quantity and the matched-fit rule once each before using them. The as-distributed qualification remains beside both the pilot design and its medians. In Note 3 the degeneracy definition, affected fits and scope of each exclusion replace repeated descriptions of the same embeddings. Note 4 states that every fitted strength enters the analysis after listing the extensions.

In Note 5 the scaling condition carries through the paragraph on task counts. Note 7 keeps the full tool tuning rule with the default-size exclusions. Note 8 attaches the search limit to the finding. Note 9 states the refit total once alongside its two components and confirms that all were scored. No numerical occurrence required retirement for a deleted repeat. The two working paths removed from Notes 5 and 12 were provenance pointers. Code and data availability is recorded in the main manuscript.

## Pointers and open questions

- Note 5, line 3 and Table S9, line 4 identify the conditioned comparison. Main Figure 3a,b shows the penalties and tools across those panels. Figure 5a is the maximum batch-score gain used in the Note 2 pilot. Its reported real RNA results use the count-only refits.
- Note 6, line 5 pairs S5 with unconditioned scVI and S7 with conditioned scVI. The label `tab:4` resolves to S7. Note 9, line 9 limits the S4 pointer to original sweep and baseline coverage. Supplementary Figure `fig:s4a` resolves to S1a.
- Note 11, line 11 cites both Table S12 for the batch scores and Note 10, line 4 for the gaps on the two simulations. The review restored the latter pointer. The literal note, table and figure references in the edited prose were checked against their destinations. No pointer question remains.
- **F03, for the authors.** Which cell types, and how many out of the retained total, does the reference batch contain in the count-only lung and human–mouse immune refits? Note 1, line 52 reports 10 of 17 and 14 of 19 for the original inputs. Table S1, lines 11 and 15 describes those inputs. Note 3, line 23 describes lung after the refit. The original counts remain as printed. No refit reference-batch count has been inferred.
- **F23, for the figure editor.** The embedded legends still say “plain scVI”. The legend in `figS4a.png` should read “conditioned scVI” and the one in `figS4b.png` should read “unconditioned scVI”. The includes are at `figures.tex`, lines 3 and 9.
- The positive gain printed as 0.000 in Note 11, line 5 is the rounded gain in Table S12, line 15. Note 2, lines 9 and 11 distinguishes the original-input pilot medians from Figure 5a. Note 12, line 5 assigns 170 fits to the peak check and gives the two-matrix scope separately. Beyond the reference-batch question, these readings required no numerical correction. Note 10 and Tables S10 and S11 still carry the original-strength replication caveat pending its rerun.

## Length, ledger and checks

Counts cover the edited notes and captions. They use whitespace-delimited words, treating an inline formula or a cross-reference as one word and a nonbreaking space as a space. Headings, run-in labels, comments, LaTeX commands and display mathematics are excluded. Sentence counts retain terminal punctuation from displays and count the end of a paragraph as a boundary.

| Prose | Words before | Words after | Mean words per sentence before | Mean after |
| --- | ---: | ---: | ---: | ---: |
| Notes 1–9, 11 and 12 | 3,796 | 3,784 | 14.4 | 18.5 |
| Table captions S1–S9 and S12–S14 | 786 | 768 | 14.6 | 14.0 |
| Figure captions S1a and S1b | 77 | 75 | 8.6 | 8.3 |

The longest revised note sentence has 34 words and the longest paragraph has 183. Each note is within its individual growth limit. The longest table caption has 101 words. The first author's exception to SI-123 applies to the standardised-latent pilot in Note 2, line 13, which retains its collapse counts and interpretive limits.

Pass 49 added 125 re-anchors and six dependency copies. The review revised 24 anchor locations in place, including returning the restored S6 grid value and Note 11 pointer to their own passages. Each re-anchor still supersedes the original entry in an earlier ledger. Only the Pass 49 copy of P45_124 received the requested `not-live` retirement. Its historical input value, selector and dependent expressions remain intact. No new re-anchor ID was needed in 49b.

The numerical preservation rule takes precedence over spelling out the approved fractions “3 of 4” and “8 of 9” (Note 1, line 52 and Note 3, line 5). The replication files were reserved for the rerun, and the two legend edits were deferred at the lead's request.

| Required check | Result |
| --- | --- |
| Number ledger | `ledger check: OK`. All 125 re-anchors name distinct predecessors from earlier ledgers. |
| Pytest | 169 passed. The same 16 test IDs failed before and after editing. |
| Conversion | The same two failures before and after editing concern the main manuscript's cited set and literal first mentions of figures and tables. |
| Table regeneration | Both generators ran. The score generator matched all 90 checked cells to Figure 3. Against the approved text, each of the 12 edited tables differs on its caption line only. |
| Offline build | The main PDF has 36 pages and all five images. The supplement has 18 pages and both images. All references resolved. The build reported 20 overfull boxes in the two main-text paragraphs with author notes at lines 208 and 278. No supplement failure was reported. |

A separate comparison verified the note wrappers, equation environments, labels, figure commands, table bodies and frozen sources against the approved text. Every protected numerical value remained in the supplement, and no edited file introduced a new protected value.

## Pass 49b: review fixes

File names in this table are relative to `paper/supp/`. Generated captions were edited in their generators and the line numbers below point to their printed text.

| Finding ID | What changed or why deferred | File and line |
| --- | --- | --- |
| F01 | Separated the 170 peak fits from S14's mean batch and biology scores on both matrices. | `note12.tex:5` |
| F02 | Restored the additional conditioned immune setting of 0.03 for the JS discriminator and the reference and pooled critics, with the Note 4 pointer. | `tableS6.tex:3` |
| F03 | Limited the coverage counts to the data as distributed in the original sweep. The count-only reference-batch contents are an author question above. | `note1.tex:52` |
| F04 | Restored retention as distributed in the original fits, with Notes 3 and 12. Attached the family pointer directly to Family. | `tableS1.tex:5` |
| F05 | Identified the 15 methods as the conditioned comparison of Figure 3a,b within each task. | `tableS9.tex:4` |
| F06 | Named the decoder in S1a and stated why the degenerate embeddings enter neither tuned-strength nor strong-settings results. | `note3.tex:9` |
| F07 | Restored the reported-results scope of the 3,481-embedding check and retained the contributing sets. | `note3.tex:9` |
| F08 | Defined local inverse Simpson's index before identifying graph integration LISI and its batch labels. | `note3.tex:13` |
| F09 | Explicitly stated that no setting was re-chosen on the scaled score. | `note5.tex:3` |
| F10 | Limited Part D to seeds and available counts for the sweep, input pilots and baselines. Identified what Notes 1 and 2 and S3 supply. | `tableS2.tex:5` |
| F11 | Named the penalties' genes or gene-activity features as the common features and defined Input as the values each tool reads. | `tableS3.tex:5` |
| F12 | Identified the absent adversary row and referred to Note 7, which specifies the batch-conditioned decoder only. | `tableS5.tex:4`, `note7.tex:3` |
| F13 | Located the scvi-tools adversary in Part A only and referred to Note 7 for its decoder. | `tableS12.tex:4`, `note7.tex:3` |
| F14 | Made the index-limit failure the reason for the embedding-only call. Kept the correction step's independence and the two matching embeddings as justification. | `note7.tex:11` |
| F15 | Cited Table S12 and Note 10 together for conditioned scVI on the simulations. | `note11.tex:11` |
| F16 | Introduced the standardised-latent pilot and identified its as-distributed, original-sweep inputs, the reported count-only inputs and the matching rule. | `note2.tex:9` |
| F17 | Restored the database name Europe PMC. | `note8.tex:7` |
| F18 | Stated the batch-label input rule for the decoder designs across models. | `note1.tex:16` |
| F19 | Restored the spectral-normalisation statement for all networks. | `note1.tex:50` |
| F20 | Gave the complete breakdown of the 1,915 scored fits into the real RNA and ATAC peak fits. | `note9.tex:11` |
| F21 | Named the simulation 2 batch score and selection score in the same terms as the simulation 1 scores. | `note11.tex:5` |
| F22 | Gave the per-task maximum mean selection score on each tool's 10-dimensional grid as the tuning criterion. | `tableS7.tex:4` |
| F23 | Deferred to the figure editor as requested. The two image legends still say “plain scVI”. | `figures.tex:3`, `figures.tex:9` |
| F24 | Identified the absent lung isolated-label panels and pointed to their explanation in Note 3. | `figures.tex:4`, `note3.tex:23` |
