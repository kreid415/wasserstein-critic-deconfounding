# Pass 33: statements and numbers that left the main text and are not in the supplement

For the lead to move. Each entry gives the sentence as it stood in `paper/manuscript/main.tex` at base commit `11322d5`, and the
supplementary note where it would fit. Collapse-rate content and fit counts are not listed (removed by decision 3.2 and 3.3 of the
task). Statements that the supplement already makes were dropped without an entry; the supplement files were not edited.

Step B (`paper/pass33_changelog.md`, "Step B: supplement") moved the entries below into the supplement. Each moved entry carries a
"Moved to:" line or column; the entries about published methods and the signed $-0.0004$ are marked "Not moved".

## 1. Searched databases (task section 5; the Background now says "To our knowledge")

> In searches of OpenAlex, arXiv and Europe PMC, we found no study comparing JS, W1 and MMD or OT objectives on one stock scVI
> backbone. This absence rests on those searches and is not exhaustive.

Would fit: Supplementary Note 10 (analysis choices and limitations), as the basis of "To our knowledge".

Moved to: Supplementary Note 10, new last paragraph "Literature search." (Jensen--Shannon, Wasserstein-1, maximum mean discrepancy
and optimal transport written out).

## 2. Numbers of the main text that no supplement file prints

| Number(s) | Sentence as it stood (Results, "Trade-off curves and Pareto frontiers" or "Placement") | Would fit | Step B |
|---|---|---|---|
| 0.287, 0.516 | The barycenter critic reached the lowest biology score of the six penalties in all 12 real task--decoder pairs, the low-signal immune pair included (0.287 to 0.516). | Supplementary Note 7, or the caption of Supplementary Figure S6 | Moved to: Supplementary Note 7, paragraph "Strong settings." |
| 0.466, 0.397 (with 0.633, 0.722) | On lung with the batch-conditioned decoder, its strongest setting ended below plain scVI on both scores (batch 0.466 and biology 0.397, against 0.633 and 0.722). | Supplementary Note 7, or the caption of Supplementary Figure S6 | Moved to: Supplementary Note 7, paragraph "Strong settings." |
| $-0.0004$ (signed form) | These counts therefore mix small gains, small losses and near-ties (Supplementary Table S14 prints the Sinkhorn divergence on pancreas, $-0.0004$, as a tie). | Already said unsigned in the caption of Supplementary Table S14 ("0.0004 below plain scVI's 0.6850"); no move needed unless the signed form is wanted | Not moved: the caption of Supplementary Table S14 already says it unsigned |

The new main text keeps 0.036, 0.213 and 195 (the other three numbers the task names as absent from the supplement).

## 3. Statements without a number, or whose summary form no supplement file makes

| Sentence as it stood | Where in the old main text | Would fit | Step B |
|---|---|---|---|
| In 44 of the 55 pairs of adjacent penalties in a task's order (17 of 25 with the batch-conditioned decoder, 27 of 30 with the unconditioned decoder), ... | Results, ranking | Supplementary Note 6 or the caption of Supplementary Table S6 (the main text keeps "44 of the 55" and drops the split by decoder) | Moved to: Supplementary Note 6, one sentence at the end of the last paragraph |
| With the batch-conditioned decoder, the penalties scored above plain scVI's selection score on 3 (discriminator), 4 (reference critic), 5 (pooled critic), 5 (barycenter critic), 4 (MMD) and 4 (Sinkhorn divergence) of the six real tasks. | Results, placement | Caption of Supplementary Table S14 (the main text now says "three to five") | Moved to: Supplementary Note 7, new last paragraph (placement detail) |
| The 36 differences from plain scVI ran from $-0.023$ to $+0.045$ (median $+0.006$), and 11 of them were smaller than 0.005 in size, against seed standard deviations of the penalty's selection score of 0.001 to 0.016 in those cells. | Results, placement | Caption of Supplementary Table S14 (the main text keeps the range and median and says "several were smaller than 0.005 in size") | Moved to: Supplementary Note 7, new last paragraph (placement detail) |
| The transferred strengths were 0.1--0.3 for the discriminator, 0.3--3 for the reference and barycenter critics, 1 for the pooled critic, 30 for MMD and 1--100 for the Sinkhorn divergence. | Results, placement | Supplementary Note 7 or Supplementary Table S14 | Moved to: Supplementary Note 7, new last paragraph (placement detail) |
| With the unconditioned decoder, the six frontiers ended 0.007--0.029 below. The hypervolume up to that level had medians of 0.086--0.102 for every penalty and decoder except the discriminator with the batch-conditioned decoder, 0.063 (Supplementary Figure S8; Supplementary Table S8). | Results, Pareto frontiers | Supplementary Note 7 (the main text keeps "its hypervolume was also the lowest of all penalties and decoders") | Moved to: Supplementary Note 7, paragraph "Strong settings." |
| Marker-gene overlap was 0.390 to 0.399 for every penalty and plain scVI, with differences at most 0.007. | Results, direct biology check | Supplementary Note 12 (the main text keeps 0.390 to 0.399) | Moved to: Supplementary Note 12, one sentence at the end of the last paragraph |
| Hypervolume and the share of non-dominated strengths describe other aspects of the curves, so their orders need not agree with a ranking at a single batch score. | Discussion | Supplementary Note 7 | Moved to: Supplementary Note 7, last sentence of the paragraph "Strong settings." |
| scStarCorrect also aligns every batch to one fixed reference batch, through a domain-aware discriminator whose loss form its abstract does not state. | Background | No note fits (literature); the main text keeps "aligns every batch to a fixed reference batch" | Not moved (published method) |
| iMAP trained a Wasserstein generative adversarial network with gradient penalty (WGAN-GP) critic and corrected every dataset towards one unchanged anchor dataset. iDLC, a preprint, trains a WGAN-GP critic, with a Sinkhorn transport term in the generator loss, to map each source batch onto a reference batch. ... ResPAN combines a Wasserstein generative adversarial network (GAN) with random-walk mutual-nearest-neighbour pairing. IMAAE uses a WGAN-GP-form loss, an anchor batch and known cell labels. | Background | No note fits; the main text keeps the target of each method (reference batch, other batches, intermediate batch) and drops the WGAN-GP form and "random-walk" | Not moved (published methods) |
| AIF pairs a real-versus-reconstructed discriminator with a batch classifier the encoder is trained against. ABC trains an autoencoder against a multi-class batch discriminator alongside cell-type classifier branches that use labels. | Background | No note fits; the main text keeps what distinguishes each (the real-versus-reconstructed discriminator; the label-using branches) | Not moved (published methods) |
| MMD-ResNet trains a residual network to match one batch's distribution to another's. SAUCIE applies an MMD penalty against a reference batch on an internal layer, and trVAE places an MMD term across conditions in the first decoder layer. uniPort couples a variational autoencoder with minibatch unbalanced OT. | Background | No note fits; the main text groups them as methods that apply MMD between batches or conditions, and uniPort as using minibatch unbalanced OT | Not moved (published methods) |
| Single-cell RNA sequencing (RNA-seq) captures each cell's transcriptional state at one time point, ... | Background | No note fits ("at one time point" dropped) | Not moved (published methods and background) |
