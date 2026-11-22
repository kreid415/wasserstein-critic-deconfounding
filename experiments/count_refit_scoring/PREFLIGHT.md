# PREFLIGHT: count_refit_scoring

**Verdict: GO**  (checked 2026-11-22T16:29:40Z; plan_sha d2905e72878f8769)

## Plan

- **question**: Score every finished count-only refit latent (1,823 GPU fits fitted by 2026-11-22 11:28 EST + 64 CPU tool fits) with the paper's unchanged scIB scorer (commit 10a1ca5) under the fixed-seed JHPCE wrapper, so the refit numbers can replace the as-distributed fits in the figures.
- **primary_outcome**: Per-latent scIB metric row (13 metrics) written by score_scib_native.py, from which the PLAN.md batch and biology scores are later computed; scoring only, no comparison is made in this run.
- **unit_of_analysis**: one fitted latent (tag = experiment x task x arm x strength x condition x seed)
- **split_unit**: none: unsupervised scoring of each latent on all cells of its task; no train/test split
- **selection_rule**: none in this run; tuned-strength selection happens later in the existing figure scripts, unchanged
- **n_comparisons**: 1
- **multiple_comparison_correction**: none needed: this run makes no comparison or test (scoring only); the paper's pre-registered analysis and its correction are unchanged
- **data_filters**: count-only cells: prepped_scib/<task>__valid.h5ad for the four RNA tasks; scIB peak files <task>__scib.h5ad for atac_small_peaks/atac_large_peaks; only tags in ledger state 'fitted' with a non-empty latent

## Items

| id | severity | area | status | evidence |
|---|---|---|---|---|
| PF-01 | blocking | Pre-declaration | pass | [auto:pf_check_plan] plan complete (sha d2905e72878f8769) |
| PF-02 | major | Multiple comparisons | n/a | no comparison or test is made in this run (scoring only); paper analysis and its comparisons are unchanged |
| PF-03 | blocking | Unit of analysis | n/a | scoring-only run: each latent is scored once on all cells of its task; no fitting, split, tuning or selection happens in this run (unsupervised scIB scoring, no train/test split) |
| PF-04 | blocking | ID integrity | pass | 1,823 fitted tags unique in ledgers (1823 unique of 1823) and all present in manifests/count_refit.tsv (1851 rows, 1851 unique), sha256 8a5f9c48e57c8506... identical on cluster job copy and local HEAD 334d3d0; CPU tool tags in count_refit_cpu.tsv (sha 11870ce3...) use different arm names (harmony... |
| PF-05 | major | Nesting of factors | n/a | no factors are compared against each other in this run; scIB batch/label keys come from the unchanged dataset registry |
| PF-06 | blocking | Selection bias | n/a | scoring-only run: each latent is scored once on all cells of its task; no fitting, split, tuning or selection happens in this run |
| PF-07 | blocking | Matched comparison | n/a | no arms are compared in this run; all latents are scored by the same scorer commit 10a1ca5, same wrapper, same znver2 node type, same fixed LISI seed |
| PF-08 | blocking | Aggregation | n/a | no pooling in this run; coverage is checked later when the figure tables are rebuilt from all 1,915 scores |
| PF-09 | blocking | No-op baselines | n/a | no perturbation or identity knob in this run |
| PF-10 | blocking | Sample size | n/a | no subsampling or stratification: every task scored on all its cells |
| PF-11 | major | Metric vs model structure | n/a | metric suite and model structures unchanged from the paper (all latents n_latent-dim vectors, scored per scIB) |
| PF-12 | blocking | Metric implementation | pass | scorer unchanged (10a1ca5); fixed-seed wrapper ported to count-refit at a2fff3a (wrapper 788af05) and exercised on 57 timing-test latents 2026-11-19 (arrays 37147970-75, rerun 37148509/10): 57/57 score files in count_refit_scoring/count_refit_test/run1/scores; scorer equivalence record docs/SCORE... |
| PF-13 | major | Estimator noise | n/a | LISI subsample seed fixed by the preload library (pinned sha256), so rescoring is deterministic; seed variance across fits is handled in the paper analysis, not here |
| PF-14 | major | Test vs control | n/a | no new design; same scoring as the paper's pre-registered analysis |
| PF-15 | major | Attribution | n/a | no mechanism is attributed in this run |
| PF-16 | blocking | Timing confounds | n/a | no runtime number is reported; times below are used only to size requests |
| PF-17 | blocking | Cost estimate | pass | pilot = 57-latent scoring test at production settings (same scorer, wrapper, node type, data files). Measured per task: pancreas 464 s, lung 258 s, immune 1,578 s, immune_hum_mou 4,336 s, atac_small 381-447 s, atac_large 2,432-4,246 s (rerun 37148509, 7/7 COMPLETED at 192G). Time limits (score_si... |
| PF-18 | major | Co-scheduling | pass | 1 CPU per task; memory from measured peaks x ~1.1-1.15: pancreas 18G (14.8 GiB), lung 3G (1.87), immune 14G (11.8), immune_hum_mou 40G (33.3), atac_small 24G (20.3 GiB in rerun 37148510), atac_large 192G (peak 147-174 GiB in rerun 37148509; ~9% headroom, cannot be raised: budget per-job limit 192... |
| PF-19 | blocking | Launch manifest | pass | every one of 1,823 fitted tags: in manifest, manifest 'counts' flag = valid for RNA tasks (1,681) and scib for ATAC peak tasks (142), task/arm equal ledger row, latent .npz non-empty; problems {} (check run on JHPCE 2026-11-22 11:28 EST). Planner re-checks manifest membership, latent and data fil... |
| PF-20 | major | Count reconciliation | pass | independent count: ledger state 'fitted' = 1,823 (1,748 in cr1-cr4 ledger, 75 in cpL ledger) = non-empty .npz count 1,823 in latents/; CPU tool latents 64 = 64 rows of count_refit_cpu.tsv and 64 OK lines of MANIFEST.sha256 (sha256sum -c). Remaining 28 GPU fits still running are scored in a later ... |
| PF-21 | major | Replicates vary | n/a | seeds are a property of the fits, already run; scoring itself is deterministic with the fixed LISI seed |
| PF-22 | blocking | Output persistence | pass | each task writes scores/<tag>.csv (one row: tag, experiment, task, arm, lam, n_latent, cond, seed, latent_sha256, 13 metrics, provenance incl. score_site, lisi_preload_sha256) plus logs/<tag>.log; valid files are kept and skipped on rerun; scratch purge (30 days) handled by harvesting the concate... |
| PF-23 | blocking | Provenance and inclusion | pass | data filters fixed by manifest 'counts' column: RNA tasks use prepped_scib/<task>__valid.h5ad (count-only cells; fingerprints checked in each fit job against docs/prepped_fingerprints_valid.json), ATAC uses <task>__scib.h5ad (docs/prepped_fingerprints_scib.json) |
| PF-24 | major | Config vs input | pass | same scorer and parameters ran on all six task families in the scoring test (57/57 score files); blank cell_cycle_conservation/trajectory on ATAC and trajectory on pancreas/lung are expected (SCORING.md step 6) |
| SC-01 | blocking | splits | n/a | scoring-only run: each latent is scored once on all cells of its task; no fitting, split, tuning or selection happens in this run (unsupervised scIB scoring, no train/test split) |
| SC-02 | blocking | splits | n/a | no cohorts pooled and no factor-vs-factor scoring in this run; batch/label keys per task from configs/dataset_registry.json, unchanged |
| SC-03 | blocking | splits | n/a | scoring-only run: each latent is scored once on all cells of its task; no fitting, split, tuning or selection happens in this run (unsupervised scIB scoring, no train/test split) |
| SC-04 | major | splits | n/a | scoring-only run: each latent is scored once on all cells of its task; no fitting, split, tuning or selection happens in this run (unsupervised scIB scoring, no train/test split) |
| SC-05 | blocking | gene panel | n/a | no gene panel, vocabulary or HVG step in scoring; features fixed in the prepped files used by the fits |
| SC-06 | major | gene panel | n/a | no gene panel, vocabulary or HVG step in scoring; features fixed in the prepped files used by the fits |
| SC-07 | blocking | perturbation | n/a | no perturbation, thinning or filtering axis in this run |
| SC-08 | blocking | perturbation | n/a | no perturbation, thinning or filtering axis in this run |
| SC-09 | blocking | perturbation | n/a | no perturbation, thinning or filtering axis in this run |
| SC-10 | major | gene panel | n/a | no gene panel, vocabulary or HVG step in scoring; features fixed in the prepped files used by the fits |
| SC-11 | blocking | inputs | pass | batch and label keys resolved by name from configs/dataset_registry.json in the archived commit; the same registry scored the 57 test latents of all six task families without error |
| SC-12 | major | claims | n/a | no disentanglement claim is made in this run |
| SC-13 | major | metrics | n/a | no cohorts pooled and no factor-vs-factor scoring in this run; batch/label keys per task from configs/dataset_registry.json, unchanged |
| SC-14 | blocking | metrics | n/a | no block-structured latents; every latent is scored as one embedding |
| SC-15 | major | metrics | n/a | no block-structured latents; every latent is scored as one embedding |
| SC-16 | blocking | metrics | pass | no subsampling: kNN metrics (kBET, LISI, graph connectivity) run on all cells of each task, as in the paper; all six task families scored without error in the test |
| SC-17 | major | metrics | pass | scorer leaves non-computable metrics blank (cell_cycle_conservation/trajectory on ATAC, trajectory on pancreas/lung), checked again in SCORING.md step 6; no placeholder values |
| SC-18 | major | aggregation | n/a | no pooling across datasets in this run |
| SC-19 | major | inputs | pass | score_array.sh accepts an existing file only if it holds exactly one row of this tag, this latent sha256, scored at the expected commit from a clean checkout; stage folder count_refit/scores is new (no earlier files) |
| SC-20 | blocking | runners | pass | scpf_scan_fallbacks on score_array_fixed_seed.sh + score_array.sh: ok, 0 problems; every failure path exits non-zero (codes 3/8/9/10) with FATAL message |
| SC-21 | minor | metrics | n/a | no continuous-factor metric or field-standard claim in this run |
| SC-22 | minor | claims | n/a | no continuous-factor metric or field-standard claim in this run |
