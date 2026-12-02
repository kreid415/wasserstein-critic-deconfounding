# PREFLIGHT: minimax_arm

**Verdict: GO**  (checked 2026-12-02T20:09:56Z; plan_sha ac61a7472bf82227)

## Plan

- **question**: Fit and score the minimax JS discriminator arm (discriminator_minimax: identical to the paper's JS discriminator except the encoder term, adv_term = -CE(classifier(z), true batch), unbounded, weighted by the strength lambda; the form used by scCRAFT, scDREAMER, scIB-E GAN, Cell BLAST and CPA) on one copy of each of the 285 JS discriminator rows of the count-only refit manifest (manifests/count_refit.tsv), at commit f2be268, so the arm can be added to the analysis beside the JS discriminator.
- **primary_outcome**: Per-latent scIB metric row (13 metrics) from the paper's unchanged scorer (commit 10a1ca5, fixed-seed JHPCE wrapper) for each of the 285 minimax latents; fitting and scoring only, no comparison is made in this run.
- **unit_of_analysis**: one fitted latent (tag = experiment x task x arm x strength x condition x seed)
- **split_unit**: none: unsupervised fit and scIB scoring on all count-only cells of each task; train_size 0.9 is scvi-tools' internal early-stopping split, identical to the JS discriminator rows
- **selection_rule**: none in this run; the comparison with the JS discriminator (tuned-strength readout of prereg_rules, with discriminator_minimax registered as its own arm) is pre-declared in a separate analysis record before any minimax score is read
- **n_comparisons**: 1
- **multiple_comparison_correction**: none needed: this run makes no comparison or test (fit and score only); the analysis record declares its own correction
- **data_filters**: count-only cells: prepped_scib/<task>__valid.h5ad for pancreas, lung, immune, immune_hum_mou; scIB peak files <task>__scib.h5ad for atac_small_peaks and atac_large_peaks; manifest 'counts' column as in the JS discriminator rows

## Items

| id | severity | area | status | evidence |
|---|---|---|---|---|
| PF-01 | blocking | Pre-declaration | pass | [auto:pf_check_plan] plan complete (sha ac61a7472bf82227) |
| PF-02 | major | Multiple comparisons | n/a | no comparison or test in this run (fit and score only); the analysis record declares its comparisons and correction |
| PF-03 | blocking | Unit of analysis | n/a | fit-and-score run: each latent is fitted and scored on all count-only cells of its task; no train/test split, tuning or selection happens in this run (scvi-tools' internal train_size 0.9 early-stopping split is identical to the JS discriminator rows) |
| PF-04 | blocking | ID integrity | pass | 285 minimax tags unique (285 of 285); 0 collide with the 1,851 tags of the refit of record manifests/count_refit.tsv (sha256 8a5f9c48, same as the scoring record PF-04); job tag files mm1 144 + mm2 132 + mmL 9 = 285, no duplicates, union equals the manifest; quick test mmT 4 tags all in the manifest |
| PF-05 | major | Nesting of factors | n/a | no factors are compared against each other in this run; scIB batch/label keys come from the unchanged configs/dataset_registry.json |
| PF-06 | blocking | Selection bias | n/a | fit-and-score run: each latent is fitted and scored on all count-only cells of its task; no train/test split, tuning or selection happens in this run (scvi-tools' internal train_size 0.9 early-stopping split is identical to the JS discriminator rows) |
| PF-07 | blocking | Matched comparison | pass | [auto:pf_check_matched_arms] arms matched on 7 fields (varied: []); arms compared: discriminator (285 rows of manifests/count_refit.tsv, sha256 8a5f9c48) vs discriminator_minimax (285 rows of manifests/count_refit_minimax.tsv, sha256 f02c0c8c), all columns except tag and arm identical row for row... |
| PF-08 | blocking | Aggregation | n/a | no pooling in this run; coverage of minimax vs JS discriminator across the 6 tasks is checked in the analysis record (SC-18 there) |
| PF-09 | blocking | No-op baselines | n/a | no perturbation or identity knob; lam <= 0 is refused for the arm (fit_paper_config.py); the change leaves existing arms bit-identical (34/34 configurations, hidden check D1, f2be268) |
| PF-10 | blocking | Sample size | n/a | no subsampling: every task fitted on all count-only cells; 3 seeds per configuration, as the matched JS discriminator rows |
| PF-11 | major | Metric vs model structure | n/a | metric suite and latent structure unchanged from the paper (10-dim scVI posterior mean scored by scIB) |
| PF-12 | blocking | Metric implementation | pass | scorer unchanged (10a1ca5) with the fixed-seed JHPCE wrapper; validated in experiments/count_refit_scoring/PREFLIGHT.md PF-12 (57/57 timing-test latents) and used for all 1,915 refit scores incl. the 285 matched JS discriminator latents |
| PF-13 | major | Estimator noise | n/a | LISI subsample seed fixed by the scorer wrapper, so scoring is deterministic; seed variance across fits is addressed in the analysis record (3 seeds, as the JS discriminator) |
| PF-14 | major | Test vs control | pass | design holds the test condition (285 minimax fits) and its control (the same 285 configurations already fitted and scored with the JS discriminator fool loss); metric (scIB) is not a function of the training loss |
| PF-15 | major | Attribution | n/a | no mechanism is attributed in this run |
| PF-16 | blocking | Timing confounds | n/a | no runtime is reported as a result; fit times are used only to size requests |
| PF-17 | blocking | Cost estimate | pass | pilot = JS discriminator timing test at production settings (experiments/count_refit/fit_minutes.csv: lung 8, pancreas 11, immune 15, immune_hum_mou 15, atac_small_peaks 40, atac_large_peaks 70 min per fit at 8 fits per L40S, strength 10); the minimax arm differs by one cross-entropy line in the ... |
| PF-18 | major | Co-scheduling | pass | 8 fit lanes per L40S and 10 CPUs as the refit; refit 8-lane jobs measured MaxRSS 75-76 GiB (sacct batch step 37147869/73/75, 37155730) at 128 GB -> 96 GB requested for mm1/mm2 (~79% use); mmL 3 lanes 5 CPUs 192 GB as the refit's ATAC large job (37147878, MaxRSS 211 GiB summed over processes at 19... |
| PF-19 | blocking | Launch manifest | pass | [auto:pf_check_manifest (per task)] 285/285 rows carry arm=discriminator_minimax, n_critic 1, adv_input mean, zstd 0, n_latent 10, zinb, batch 128, train_size 0.9, extra {}, counts valid (RNA)/scib (ATAC), max_epochs per task as the JS discriminator rows of manifests/count_refit.tsv {'atac_large_... |
| PF-20 | major | Count reconciliation | pass | independent count from the user-confirmed scope (2026-12-02): lung 66, pancreas 66, immune 69, immune_hum_mou 66, atac_small_peaks 9, atac_large_peaks 9 = 285; manifest per task identical (36/30, 36/30, 36/33, 36/30 unconditioned/conditioned; 9 conditioned per ATAC task); seeds 100-102 in every task |
| PF-21 | major | Replicates vary | pass | [auto:pf_check_replicates_differ] 3 of 3 replicates distinct (seeds 100/101/102 of the 285 matched JS discriminator fits, 95 configurations each, iLISI/NMI/ASW_label; crscores from count_refit_scores_20261125.tgz); the minimax rows use the same seeds column |
| PF-22 | blocking | Output persistence | pass | prod_fit_job.sh (as the refit) writes each latent .npz, a status file for diverged/nonfinite_latent outcomes (scripts/fit_outcome.py; diverged = NonFiniteLossError, exit 23) and a harvest tar + SHA256SUMS on /fastscratch; scoring writes one score row per latent; prepped inputs dated 2026-11-18 ar... |
| PF-23 | blocking | Provenance and inclusion | pass | counts column per task: valid (prepped_scib/<task>__valid.h5ad) for the 4 RNA tasks, scib (<task>__scib.h5ad) for both ATAC peak tasks, identical to the JS discriminator rows; files present on JHPCE fastscratch 2026-12-02 (ls); fingerprints checked in each fit job against docs/prepped_fingerprint... |
| PF-24 | major | Config vs input | pass | identical configurations ran for the JS discriminator on all six tasks (285/285 scored, 0 diverged, crscores); the new term needs no extra parameter (extra {} in all 285 rows) |
| SC-01 | blocking | splits | n/a | fit-and-score run: each latent is fitted and scored on all count-only cells of its task; no train/test split, tuning or selection happens in this run (scvi-tools' internal train_size 0.9 early-stopping split is identical to the JS discriminator rows) |
| SC-02 | blocking | splits | n/a | no cohorts pooled; batch/label keys per task from configs/dataset_registry.json, unchanged |
| SC-03 | blocking | splits | n/a | fit-and-score run: each latent is fitted and scored on all count-only cells of its task; no train/test split, tuning or selection happens in this run (scvi-tools' internal train_size 0.9 early-stopping split is identical to the JS discriminator rows) |
| SC-04 | major | splits | n/a | fit-and-score run: each latent is fitted and scored on all count-only cells of its task; no train/test split, tuning or selection happens in this run (scvi-tools' internal train_size 0.9 early-stopping split is identical to the JS discriminator rows) |
| SC-05 | blocking | gene panel | n/a | gene/peak panels unchanged from the refit (same prepped files as the JS discriminator rows) |
| SC-06 | major | gene panel | n/a | no model with a fixed gene vocabulary (scVI encoder trained on the task's features) |
| SC-07 | blocking | perturbation | n/a | no perturbation axis in this run |
| SC-08 | blocking | perturbation | n/a | no perturbation axis; each task uses all its count-only cells, as the matched JS discriminator rows |
| SC-09 | blocking | perturbation | n/a | no perturbation generator; count-only cells as prepared for the refit |
| SC-10 | major | gene panel | n/a | feature counts unchanged from the refit prepped files (same files and preprocessing as the JS discriminator rows) |
| SC-11 | blocking | inputs | pass | batch and label keys resolved by name from configs/dataset_registry.json, unchanged since the refit, where the same 285 configurations ran and scored |
| SC-12 | major | claims | n/a | no disentanglement or batch-below-biology claim is made in this run |
| SC-13 | major | metrics | n/a | no factor-pair scoring |
| SC-14 | blocking | metrics | n/a | not a block-structured model: 10-dim scVI latent scored per scIB |
| SC-15 | major | metrics | n/a | not a block-structured model |
| SC-16 | blocking | metrics | pass | scIB kNN parameters unchanged from the refit scoring, valid on the same six tasks and cell counts (285/285 JS discriminator latents scored) |
| SC-17 | major | metrics | pass | a fit whose loss becomes non-finite is recorded as status 'diverged' with detail (scripts/fit_outcome.py write_status), never as a placeholder score; the analysis record must count diverged minimax fits as an outcome, not drop them (risk: unbounded -CE at strength 3000) |
| SC-18 | major | aggregation | n/a | no pooling in this run (analysis record) |
| SC-19 | major | inputs | n/a | no perturbation types; loader checks belong to the analysis record |
| SC-20 | blocking | runners | pass | scpf_scan_fallbacks on the 197-line diff 1dc1e93..f2be268 (scripts/, prod_command.py): ok=True, problems []; the encoder term has one branch and no try/except |
| SC-21 | minor | metrics | n/a | no continuous factors binned |
| SC-22 | minor | claims | n/a | no claim that a metric is standard is made in this run |
