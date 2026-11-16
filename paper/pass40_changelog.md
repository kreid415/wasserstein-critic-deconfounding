# Pass 40 (2026-11-16): main figures moved to the tuned strength, Figure 1 redrawn

Decisions of the first author in this session: the main comparison is the strength tuned on each task (the strength with the
highest selection score on that task and decoder), not the strength transferred from other task families; scANVI is dropped;
the standard tools are shown at their best 10-dimension setting and, in addition, at their default sizes (Harmony 50 PCs,
Scanorama 100 dimensions, PCA 50); the b* figure is split (b* dots with seed error bars; the strongest-setting dots join the
Pareto figure); a median summary panel is added to the placement figure; Figure 1 is the approved option-B redesign.
This pass changes figures and captions only. Results text, abstract, Discussion, Methods (the transfer rule) and Supplementary
Tables S7, S10, S14 and S15 still give transferred-strength values and are rewritten in the next text pass.

## Figures (file names unchanged; numbering as in main.tex now)
- Figure 1, fig1.py: option-B schematic (VAE row; before/after training with the alignment penalty; six penalty cards grouped
  network-based / explicit). Ported from the approved draft r10; the PNG is pixel-identical to it. Point clouds use RNG_SEED.
- Figure 2, figS9.py: the example pair is now ATAC small with the batch-conditioned decoder (b0 0.694, b_common 0.798 set by the
  barycenter critic, now drawn as a faint curve, b* 0.746); in-figure title cut; larger text.
- Figure 3, figS7.py: biology at b* only, with bars of plus and minus one leave-one-seed-out standard error (ranking_pairs.csv
  loso_se); writes figS7_points.csv.
- Figure 4, fig3.py: new panels a-b, biology at each penalty's strongest fitted setting (moved from Figure 3), over the Pareto
  frontiers, now c-d; writes fig3_strongest_points.csv.
- Figure 5, fig_downstream.py: tools at their best 10-dimension setting (best_lam) plus the scvi-tools adversary and the
  default-size Harmony, Scanorama and PCA 50; scANVI dropped; reads res5_biology_tuned.json (new,
  biology_check_table.tuned_means). Width in main.tex 0.9 -> 0.8 textwidth (the figure is taller).
- Figure 6, fig_scores.py: tuned penalties and tools (transfer_strength.csv best_S); rows for the default-size tools and PCA 50;
  scANVI dropped; panel b adds plain scVI without the label and colours both panels against batch-conditioned plain scVI.
- Figure 7, fig4.py: tuned penalties and tools, default-size tools (filled markers), scANVI dropped, new panel g (median change
  in batch and biology score from plain scVI over the six tasks); writes fig4_points.csv.

## Numbers the new figures show (read from the points files)
- Figure 6a: a tuned penalty scores above plain scVI in 33 of 36 penalty x task cells (median +0.015). Tools above plain scVI on
  k of 6 tasks: scvi-tools adversary 3, Harmony 10 tuned 2, Harmony 50 PCs 3, Scanorama 10 tuned 1, Scanorama 100 1, sysVI 2,
  PCA 10 0, PCA 50 1. Figure 6b: an unconditioned penalty at its tuned strength scores above batch-conditioned plain scVI in 7 of 36.
- Figure 7g medians (batch / biology change): penalties +0.020 to +0.060 / -0.009 to +0.006; adversary +0.013 / -0.011;
  Harmony 10 tuned +0.011 / -0.068; Harmony 50 PCs +0.016 / -0.044; Scanorama 10 tuned -0.117 / -0.031; Scanorama 100 -0.075 /
  -0.000; sysVI -0.031 / -0.037; PCA 10 -0.190 / -0.055; PCA 50 -0.164 / -0.032.

## Other files
- tools/biology_check_table.py: tuned_setting, DEFAULTS, tuned_means, task_rows(tool_settings="placement"|"tuned"); the
  placement reading and res5_biology.json are unchanged (byte-identical).
- Tests: test_fig_scores.py, test_pass24_figures.py (fig3, fig4, figS7), test_fig_downstream.py (plus the tuned reading),
  test_figS9.py updated; test_fig1.py unchanged and passing.
- pass40_numbers.csv (new ledger, read after manuscript_numbers.csv): the Figure 2 caption values and the re-anchored Pareto
  task counts, superseding P34_F01-F03 and MS-0106/0107; check_ledger.py reads it.
- make_figures.sh runs figS9.py, figS7.py and biology_check_table.py; both MANIFEST.sha256 files updated.
- main.tex: the seven captions; two citations (strongest settings -> Figure 4a,b; frontiers -> Figure 4c,d).

## Checks (cs-local, this commit)
- python -m pytest -q paper/tools: 152 passed; scripts/check_tests.py --base 738257c --src paper/tools -- paper/tools: OK.
- check_conversion.py: OK (0 problems; first mentions Figures 1-7); check_ledger.py: OK (pass40_numbers.csv 6 values, 0 failures).
- Regenerated data files byte-identical to an independent local run; both MANIFEST.sha256 files verify.
- build.py: FAIL only on the first author's \todo margin note at main.tex line 41 (4 overfull hbox, as in Pass 39). With
  todonotes disabled in a scratch copy the manuscript builds with tectonic: 36 pages, 7 figures; every figure page was viewed.
