# Reproducing the paper (BMC Bioinformatics resubmission, branch `paper`)

Repository: github.com/kreid415/wasserstein-critic-deconfounding. Every number in the paper is listed with its source in the
ledgers `paper/pass7_numbers.csv`, `paper/pass9_numbers.csv` to `paper/pass16_numbers.csv`, the supplement ledgers
`paper/supp-methods_numbers.csv`, `supp-analysis_numbers.csv`, `supp-records_numbers.csv`, `paper/pass17_numbers.csv` and the
later ledgers listed in `LEDGERS` of `paper/tools/check_ledger.py` (up to `paper/pass35_numbers.csv`, then
`paper/manuscript_numbers.csv`), which `paper/tools/check_ledger.py` re-reads from those sources. `D` below is the data root
`/home/kendall/experiment_data/wasserstein-critic-deconfounding` on the workstation; it holds the inputs, fits and scores, which are
not committed (they are large). Paths of the form `$D/code/wt_*` are git worktrees of this repository at the commits named.

## 1. Which commit produces what

| result | branch | commit | worktree used |
|---|---|---|---|
| fit and scoring code of the sweep and the replication | (tag at 10a1ca5) | 10a1ca5 | `$D/code/wcd_prereg-tier12-v3` |
| sweep analysis (tables, `paper_numbers.json`), run of 2026-11-05 with 447 of 448 baseline fits | sweep-paper | 8595a16 | `$D/code/wt_sweep_paper` |
| independent check of the sweep placement numbers | sweep-paper | 3280bd4 | same |
| Scanorama fit with 80 neighbours on atac_large (embedding-only call, 2026-11-11; scored with 10a1ca5) | scanorama-l80-rerun | 65c9beb | `/home/kendall/offload_work/wcd_scanorama_rerun/src` |
| sweep analysis read by the paper since Pass 35: the run of 2026-11-11 with all 448 baseline fits (analysis code equal to 8595a16's) | sweep-paper | 3280bd4 | `$D/code/wt_sweep_paper` |
| direct biology check at the first-crossing strengths read by the paper since Pass 35 (run of 2026-11-11, 784 fits) | (checkout) | 8073db6 | `/home/kendall/offload_work/wcd_res5/bio` |
| replication across training seeds, with the rule's extension step | sweep-replication | a475ea3 (prediction and rule: tag `replication-prediction-v1`, 3a90d0f) | `$D/code/wt_sweep_replication` |
| direct biology check (run at c4a793f; summary page fixed at 697cc6c) | biology-check | 697cc6c | `$D/code/wt_biology_check` |
| figures, supplement tables, paper text, PDFs | paper | this commit (Pass 15 commits from 0596835 on; supplement merged and placed in Pass 17) | `$D/code/wcd_paper` |

## 2. Data provenance

- The eight tasks are the integration-task datasets of the single-cell integration benchmark (scIB), figshare article 12420968,
  version 8 (doi:10.6084/m9.figshare.12420968.v8). Download: `curl -L -o data_download.zip
  'https://figshare.com/ndownloader/articles/12420968/versions/8'` (README.md, "Data Acquisition"; the dataset-page link in that
  section names version 1, the download is version 8).
- Per-file figshare ids, byte sizes and md5 checksums: `git show 3202725:archive/claude-science/2026-10-02/scib_raw_sources.tsv`
  (on origin/final-review-fixes). `cluster/jhpce/stage_scib.sh download|prep SOURCES_TSV REPORT_DIR` downloads serially, checks bytes
  and md5, runs `scripts/prep_scib_task.py --counts scib` and compares the prepared files with `docs/prepped_fingerprints_scib.json`.
  The prepared files used by every run are `$D/prepped_scib/<task>__scib.h5ad`.

## 3. Environments (exports committed)

| use | environment | export |
|---|---|---|
| fits (workstation) | `scvi-api` conda env (Python 3.11.15, scvi-tools 1.4.2, torch 2.13.0+cu130) | `cluster/envspec/scvi-api.explicit.txt`, `cluster/envspec/local_scvi-api_pip_freeze.txt` |
| scoring (scIB, kBET in R) | `wcd-kbet` conda env, R libraries in `$D/Rlib_kbet` | `cluster/envspec/wcd-kbet.explicit.txt`, `cluster/envspec/local_wcd-kbet_pip_freeze.txt` |
| fits and scoring on JHPCE | `/users/kreid/envs/wcd-fit`, scorer checkout `scorer_10a1ca5` | `cluster/envspec/fit-pip.txt`, `cluster/envspec/score-pip.txt` |
| sweep analysis and its check | `scvi-api` | `experiments/sweep_checks/environment_scvi-api.yml` (sweep-paper); `$D/sweep_analysis_final_20261105/ENVIRONMENT_scvi-api.yml` (the run of 2026-11-11 used the same environment, its RUN_RECORD.md) |
| Scanorama fit of 2026-11-11 and its scoring | `wcd-kbet` (scanorama 1.7.4, scanpy 1.11.5, scib 1.1.7) | versions in `$D/scanorama_l80_rerun_20261112/RUN_RECORD.md` |
| replication agreement test | `~/wcd_agreement_env` (conda -p, Python 3.11) | `experiments/sweep_replication/agreement_result/environment_agreement.txt` (sweep-replication) |
| biology check | `scvi-api` | `experiments/biology_check/environment_scvi-api.txt` (biology-check) |
| figures, supplement tables, paper tools, tests | `/home/kendall/.claude-science/conda/envs/python` (Python 3.11.15, pandas 2.3.3, numpy 2.4.6, matplotlib 3.11.0, scipy 1.17.1, pytest 9.1.1) | `paper/ENVIRONMENT_paper_tools.explicit.txt`; versions also in `paper/figure_scripts/ENVIRONMENT.txt`, `ENVIRONMENT_supp.txt` |
| PDF build | `latex` conda env: tectonic 0.16.9, pandoc 3.10 | `paper/ENVIRONMENT_latex.explicit.txt` |

## 4. Seeds

- Sweep fits: seeds 100, 101, 102 (`scripts/sweep_inputs.py`, `SWEEP_SEEDS`); baselines (scvi-tools adversary, scANVI, sysVI): seeds
  0-4; Harmony, Scanorama, PCA: one run each at seed 0 (`scripts/run_cpu_baselines.py` at 10a1ca5 refuses any other seed).
- Replication fits: seeds 0-4 (`manifests/sweep_replication_x1.tsv`, `manifests/sweep_replication_ext1.tsv`, column `seed`).
- Scoring: kBET seed 0 (column `kbet_seed` of every score file); on JHPCE the local inverse Simpson's index uses a fixed seed
  (`lisi_fix/fixed_random_device.so`).
- No random numbers in the sweep analysis, the agreement test (exact enumeration of all 2^13 sign patterns), the biology check, the
  supplement tables, or the figures, except a jitter of dots in Supplementary Figure S5a
  (`figS5.py`, `np.random.default_rng(0)`).

## 5. Re-run commands, in order (from the repository root of the worktree named)

### 5.1 Sweep fits and scores (commit 10a1ca5)
Run lists `$D/tier12_v3/rules/r4_pass2/m.r4a1.tsv` (atac_small, immune, sim1; workstation) and
`manifests/paper_manifest_stock_pilot_u5_b10_v3.pilot5.tsv` (other five tasks; JHPCE, scores in `$D/jhpce_tier12/pilot5_jhpce/scores`);
baselines `manifests/paper_manifest_stock_pilot_u5_b10_v3.x1_sinkhorn_redo.tsv`. Runner: `scripts/run_stage.py` (workstation) and
`cluster/jhpce/prod_fit_job.sh` (JHPCE). The command lines of those runs are in their logs on the data root, not in the repository.

### 5.2 Sweep analysis (sweep-paper 8595a16), as recorded in `$D/sweep_analysis_final_20261105/RUN_RECORD.md`
```
PYTHON=/home/kendall/.claude-science/conda/envs/scvi-api/bin/python NUMBA_CACHE_DIR=/tmp/wcd-numba-cache \
  bash scripts/run_sweep_analysis.sh $D/sweep_analysis_final_20261105 --baseline-dirs $D/jhpce_tier12/fillers_x1_x13 $D/sweep_baselines
```
(`--require-baselines` was not passed: one baseline row, Scanorama at 80 neighbours on atac_large, could not be fitted; RUN_RECORD.md
explains.) Output and checksums: `$D/sweep_analysis_final_20261105/MANIFEST.sha256`. Older ledger rows and `pass9_fill.py` read this
folder, so it stays as it is.

The paper reads, since Pass 35, the same analysis repeated with that fit added (sweep-paper 3280bd4, whose `scripts` and `src` equal
8595a16's), as recorded in `$D/sweep_analysis_final_20261112/RUN_RECORD.md`:
```
PYTHON=/home/kendall/.claude-science/conda/envs/scvi-api/bin/python NUMBA_CACHE_DIR=/tmp/wcd-numba-cache \
  bash scripts/run_sweep_analysis.sh $D/sweep_analysis_final_20261112 --baseline-dirs $D/jhpce_tier12/fillers_x1_x13 $D/sweep_baselines \
  $D/scanorama_l80_rerun_20261112/new_fit --jobs 6 --require-baselines
```
Output and checksums: `$D/sweep_analysis_final_20261112/MANIFEST.sha256`.

### 5.2b Scanorama with 80 neighbours on atac_large (scanorama-l80-rerun 65c9beb; scorer 10a1ca5)
The first attempt stopped in Scanorama 1.7.4's gene-expression correction step (`correct_scanpy`), which overflowed 32-bit indices
and does not feed the embedding. The option `--scanorama-embedding-only` of `scripts/run_cpu_baselines.py` at 65c9beb calls
`scanorama.integrate_scanpy` instead (off by default). `experiments/scanorama_l80_rerun/run_rerun.sh` (same commit) first refits two
saved Scanorama embeddings with that call (atac_small with 80 neighbours, atac_large with 2; both equal bit for bit), then fits and
scores the missing row; every command line, environment, input checksum and check is in
`$D/scanorama_l80_rerun_20261112/RUN_RECORD.md` (new latent sha256 5d27840485d5...).

### 5.3 Independent check of the sweep placement numbers (sweep-paper 3280bd4)
```
python experiments/sweep_checks/check_sweep_placement.py $D/sweep_analysis_final_20261105 experiments/sweep_checks/out
```

### 5.4 Replication across training seeds (sweep-replication a475ea3)
Design: `experiments/sweep_replication/replication_design.py --out DIR` (from the 10a1ca5 checkout's `scripts/`), run list
`manifests/sweep_replication_x1.tsv` (855 rows, sha256 d8d35481...f225f1), prediction and rule `PREDICTION.json` and `AGREEMENT.md`.
Fits: workstation tasks with `scripts/run_stage.py --no-score` at 10a1ca5 (tags `experiments/sweep_replication/jhpce_stage/local3.tags`,
log `$D/tier12_v3/sweep_replication/tags/local3.log`; the launcher of the extension step, `experiments/sweep_replication/run_ext_local.sh`,
shows the full option list); JHPCE tasks with `bash experiments/sweep_replication/jhpce_stage/run_shard.sh <shard>` (Slurm jobs and
shards in `experiments/sweep_replication/README.md`). Extension step (40 fits, `manifests/sweep_replication_ext1.tsv`):
`run_ext_local.sh` and `run_ext_local_score.sh` (workstation), `jhpce_stage/run_shard_ext.sh` and `jhpce_stage/scoring_ext/*.sbatch`
(JHPCE). Agreement result:
```
PY=~/wcd_agreement_env/bin/python; OUT=experiments/sweep_replication/agreement_result_with_extension
$PY experiments/sweep_replication/score_validity.py --rules-scripts scripts --manifest manifests/sweep_replication_x1_ext1.tsv \
    --scores $D/tier12_v3/sweep_replication/scores $D/sweep_replication/jhpce_scores/scores --out $OUT/score_validity.csv
$PY experiments/sweep_replication/agreement_test.py --rules-scripts scripts --manifest manifests/sweep_replication_x1_ext1.tsv \
    --scores $D/tier12_v3/sweep_replication/scores $D/sweep_replication/jhpce_scores/scores \
    --failures $D/tier12_v3/sweep_replication/failures.csv $D/sweep_replication/jhpce_scores/failures.csv --out $OUT
(cd experiments/sweep_replication && $PY make_report.py)
```
The result before the extension step: the same commands with `manifests/sweep_replication_x1.tsv` and
`--out experiments/sweep_replication/agreement_result` (its README.md).

### 5.4b Replication scores and simulated tasks in the journal supplement

Run these commands from this repository root in the paper-tools environment. The extractor uses the run list and score-validity record at commit a475ea3 to locate scores in `$D/tier12_v3/sweep_replication/scores` and `$D/sweep_replication/jhpce_scores/scores`. The replication fits used training seeds 0 to 4. The commands read existing scores and use no random numbers.

```sh
python paper/tools/replication_scores_extract.py
python paper/tools/replication_tuned.py
python paper/tools/make_supp_tables.py
```

The first command writes `paper/figure_data/replication_metric_scores.csv`. The second compares these scores with `metric_scores.csv` in the same directory. It writes the replication summaries and Supplementary Tables S10 and S11. The third reads `transfer_strength.csv` and `single_methods.csv` to write `simulation_tuned.csv` and Supplementary Table S12. It also regenerates Supplementary Tables S5, S7 and S8.

### 5.5 Direct biology check (biology-check; rules 639c302, run at c4a793f)
```
PY=/home/kendall/.claude-science/conda/envs/scvi-api/bin/python; OUT=$D/biology_check_20261105
$PY scripts/sweep_inputs.py --out $OUT/inputs --baseline-dirs $D/jhpce_tier12/fillers_x1_x13 $D/sweep_baselines
$PY scripts/biology_check.py --inputs $OUT/inputs --prepped-dir $D/prepped_scib --out-dir $OUT/run --jobs 6
$PY experiments/biology_check/make_summary.py $OUT/run $OUT/run/summary.md
```
Committed copy of the outputs with checksums: `docs/biology_check/` (`MANIFEST.sha256`).

The paper reads the check at the first-crossing strengths (code 8073db6; run of 2026-11-09 in `$D/biology_check_20261109_first_crossing/run`,
783 fits), repeated on 2026-11-11 with the Scanorama fit added (784 fits; `$D/biology_check_20261112_scanorama_l80/RUN_RECORD.md`):
```
NUMBA_CACHE_DIR=/tmp/wcd-numba-cache $PY scripts/biology_check.py --inputs $D/sweep_analysis_final_20261112/inputs \
    --prepped-dir $D/prepped_scib --out-dir $D/biology_check_20261112_scanorama_l80/run --jobs 6 \
    --strengths <paper repository>/paper/figure_data/first_crossing_strength.csv
$PY experiments/biology_check/make_summary.py $D/biology_check_20261112_scanorama_l80/run $D/biology_check_20261112_scanorama_l80/run/summary.md
```

### 5.6 Figures, supplement tables and paper text (branch paper; Python of the paper-tools environment)
```
python paper/tools/pareto_frontier.py             # Pass 23: Pareto frontier and hypervolume up to b_common (inputs of fig3.png, manuscript Figure 4 since Pass 34, Figure S8 and Table S8)
python paper/tools/collapse_common_range.py       # Pass 23: collapse rate up to b_common, rebuilt per fit from metric_scores.csv (Table 1 and Res-4 of the working outline only; since Pass 33 neither the manuscript nor Table S8 uses it)
python paper/tools/make_table1.py                 # Pass 27: Table 1 (paper/table1.tex, paper/figure_data/table1_collapse.csv) from collapse_common_range.csv
bash paper/figure_scripts/make_figures.sh          # Pass 42: main Figures 1-5 = fig1.png, fig2_methods.png, fig_scores.png, fig4.png, fig5_strong.png (and table1_tuned.csv) from paper/figure_data (checks its MANIFEST.sha256 first); fig2.png (ranks at b*) is no longer used in the manuscript or the supplement
python paper/figure_scripts/copy_sweep_tables.py  # Pass 35: copies of the sweep analysis and biology check tables from $D, checked against their runs' MANIFEST.sha256 (step 1 of the next line)
bash paper/figure_scripts/make_supp_figures.sh     # copies inputs from $D and sweep-paper; figS4a.png, figS4b.png and figS5.png (Supplementary Figures S1a, S1b and S2) and Tables S5, S7 and S8 (the tuned selection scores, checked against the Figure 3 data)
# Manuscript numbering since Pass 34 (file names unchanged, the frozen outline uses them): Figure 1 = fig1.png (fig1.py);
# Figure 2, finding b* = figS9.png (figS9.py, which since Pass 34 also draws b0, b_common and b* halfway; test paper/tools/test_figS9.py);
# Pass 43: figS1, figS2, figS3, figS6, figS7, figS8 and figS9 (png, pdf) are removed from paper/figures because they showed b*, the downstream check or the transferred strengths; their scripts stay but make_supp_figures.sh no longer runs them.
# Figure 3 = figS7.png (figS7.py); Figure 4 = fig3.png (fig3.py); since Pass 37 Figure 5, downstream biology = fig_downstream.png
# (fig_downstream.py, after figS3.py, whose figS3_values.csv it checks; test paper/tools/test_fig_downstream.py); since Pass 39 Figure 6, selection scores = fig_scores.png
# (fig_scores.py; test paper/tools/test_fig_scores.py) and Figure 7 = fig4.png (fig4.py);
# Supplementary Figures S1-S6 and S8 = figS1.png-figS6.png and figS8.png (S3 only the per-cell-type panel since Pass 37); Supplementary Figure S7 = fig2.png (fig2.py, the ranking figure); no S9.
python paper/tools/pass24_edits.py                # Pass 24 text edits, run on the 24f2665 text; then accept_changes.py and check_ledger.py
# For the journal supplement replication data and Tables S10 to S12, use section 5.4b.
python paper/tools/res2_seed_noise.py             # Pass 23: Res-2 seed-noise counts
python paper/tools/res3_curve_numbers.py          # Pass 23: Res-3 curve numbers; Pass 34 adds biology at b* against plain scVI's (n_bstar_readings, n_bstar_within_002_of_plain, median_bstar_minus_plain)
python paper/tools/res5_label_transfer.py         # Pass 23: Res-5 label transfer per task against plain scVI
python paper/tools/make_supp_tables.py --check-table4
python paper/tools/make_supp_supp-analysis.py                         # Table S8 (hypervolume, uncapped hypervolume, non-dominated share; no collapse columns since Pass 33) and the label-transfer table of Supplementary Note 9
python paper/tools/make_supp_supp-methods.py --collect                # inputs of Tables S1, S2, S4, S5 from $D (paper/figure_data/supp_methods)
python paper/tools/make_supp_supp-methods.py --check                  # Tables S1, S2, S4 and S5 (run counts) identical to the committed ones
python paper/tools/make_supp_supp-records.py collect                  # facts of Notes 10-11 from $D and git (paper/supp/supp-records_facts.json)
python paper/tools/make_supp_supp-records.py --check                  # generated blocks of Supplementary Notes 10 and 11 up to date
python paper/tools/check_ledger.py paper/supp-analysis_numbers.csv   # numbers in Supplementary Notes 4-7 and 9
```
Supplement: Notes 2-12 and Tables S1, S2, S4, S5 and S8 are input in the supplementary list of `paper/outline.tex` by
`paper/tools/pass17_edits.py` (from dc21cfc; it also writes the Pass 17 corrections). Text passes: each `paper/tools/passNN_edits.py` rewrites the text from the commit its change log names (`paper/passNN_changelog.md`,
section "Re-run"); `paper/tools/test_pass11_12_edits.py` re-runs Passes 11-22 from their starting commits and compares with their
result commits. Clean copy: `python paper/tools/accept_changes.py` writes `paper/outline_clean.tex` (generated, never edited by hand;
`--check` exits 1 when it is out of date).

### 5.7 Number, test and build checks
```
python paper/tools/check_ledger.py                                     # every ledger value re-read from its source
python paper/tools/abstract_words.py                                   # abstract word counts (limit 350)
python scripts/check_tests.py --base 93a209c --src paper/tools -- paper/tools   # Pass 22 (Pass 21: 95f44c4; Pass 20: f20fe27; Pass 19: 2ff8608; Pass 18: 6e97ebf; Pass 17: a2a2c1c; earlier: bfdd82d)
cd paper && tectonic -X compile outline.tex && tectonic -X compile outline_clean.tex   # tracked and clean PDFs
pandoc revision/reviewer_response.md -o reviewer_response.pdf --pdf-engine=tectonic      # response PDF (pandoc 3.10)
sha256sum -c paper/MANIFEST.sha256                                     # from the repository root
```
The PDFs in `paper/build/` were built from the zip of `paper/outline.tex`, `outline_clean.tex`, `refs.bib`, `supp_items.tex`,
`supp/` and `figures/` at the Pass 22 edit commits (identical to this commit for those files). PDF bytes carry a creation time, so a rebuild has
other checksums; the source checksums in `paper/MANIFEST.sha256` are the ones to compare.

## 6. Audit of 2026-11-06 (Pass 15)

Re-run on the workstation, each into a scratch folder and compared byte for byte with the committed result:
- sweep placement check (3280bd4): exit 0; `placement_summary.csv` and `check_summary.json` identical;
- replication agreement with the extension step (a475ea3): exit 0; `replication_agreement_summary.json`,
  `replication_large_gaps.csv`, `replication_readings.csv`, `replication_task_readings.csv` identical; folder MANIFEST.sha256 OK;
- biology check (697cc6c): not re-run (about 1 h 40 min); `docs/biology_check/MANIFEST.sha256` OK (27 files);
- paper: `paper/figure_data/MANIFEST.sha256` OK (16 files), `paper/figures/MANIFEST.sha256` OK (20 files),
  `make_replication.py --check` exit 0, `make_supp_tables.py --check-table4` exit 0 with no change to the tables;
- `check_ledger.py`: 501 values re-read from their sources, 507 pointers checked for the path only, 0 failures;
- `check_tests.py --base bfdd82d --src paper/tools`: OK, 61 tests passed, no WARN;
- both PDFs built with tectonic from the saved zip: tracked 46 pages and clean 40 pages, 13 of 13 figures each, no failing log class
  (2 underfull boxes each).

Not re-run here: the fits and scores (GPU and cluster time) and the sweep analysis itself (about 100 min); their outputs are covered
by the checksum files named above.

## 7. Known gaps

- The command lines of the sweep fits and of the first 855 replication fits and scores are in run logs on the data root, not in the
  repository (5.1, 5.4).
- Older commits of README.md contain a figshare browser session cookie in the data-download command (also tags
  prereg-tier12-v1/v2/v3, replication-prediction-v1 and pull-request refs 2-4). Since 2026-11-06 no branch tip has it (Pass 18
  change log, section Repository); the history was deliberately not rewritten, so the commit IDs cited here stay valid.
- Until Pass 18, `paper/pass16_numbers.csv` was not committed (`*.csv` is git-ignored), so `check_ledger.py` failed on a fresh
  clone; it is committed now.
- The fit code of the Scanorama fit of 2026-11-11 (65c9beb, branch scanorama-l80-rerun) is not in this branch's history; its clone
  is `/home/kendall/offload_work/wcd_scanorama_rerun/src` (5.2b).
- `python paper/tools/make_supp_supp-records.py --check` exits 1 ("no generated block 'timeline'") since the supplement rewrite of
  79e769d removed the generated tables from Supplementary Notes 10 and 11 at the first author's request; its `collect` step still
  writes `paper/supp/supp-records_facts.json`, which ledger rows read (Pass 35 change log).
- `sha256sum -c paper/MANIFEST.sha256` fails on 35 lines last regenerated in Pass 22 (2026-11-06) or for Res-5 (2026-11-09), for
  files changed since (the outlines, most notes and some tables and figures); Pass 35 rewrote only the lines of the files it
  changed and added lines for the changed files that had none (Pass 35 change log, section 6).

## 8. Checks of Pass 17 (2026-11-06)

Supplement merged and placed (`paper/pass17_changelog.md`): `check_ledger.py` 1,117 values re-read, 507 pointers checked for the
path only, 0 failures; `check_tests.py --base a2a2c1c --src paper/tools`: OK, 82 passed, no WARN; supplement generators `--check`
identical; tracked PDF 64 pages and clean PDF 55 pages built with tectonic from the saved zip, 13 of 13 figures, no failing log
class; response PDF 8 pages.

## 9. Checks of Pass 18 (2026-11-06)

Supplementary Table S11 numbered, supplementary headings kept with their text, Pass 16 ledger committed
(`paper/pass18_changelog.md`): `check_ledger.py` from a fresh clone on the workstation: 1,117 values re-read, 507 pointers checked
for the path only, 0 failures; tests 83 passed there; `check_tests.py --base 6e97ebf --src paper/tools`: OK, no WARN; tracked PDF 64
pages and clean PDF 55 pages built with tectonic from the saved zip, 13 of 13 figures, no failing log class; every page of the
tracked PDF viewed; response PDF 8 pages.

## 10. Checks of Pass 19 (2026-11-06)

AI-tool statement in Methods (`paper/pass19_changelog.md`): `check_ledger.py` on the workstation: OK, 0 failures;
`check_tests.py --base 2ff8608 --src paper/tools`: OK, no WARN; tracked PDF 64 pages and clean PDF 55 pages built with tectonic from
the saved zip, 13 of 13 figures, no failing log class; every changed page viewed.

## 11. Checks of Pass 20 (2026-11-06)

Declarations: ethics wording drafted, competing interests none (`paper/pass20_changelog.md`): `check_ledger.py` on the workstation: OK,
0 failures; `check_tests.py --base f20fe27 --src paper/tools`: OK, no WARN; tracked PDF 64 pages and clean PDF 55 pages built with
tectonic from the saved zip, 13 of 13 figures, no failing log class; every changed page viewed.

## 12. Checks of Pass 21 (2026-11-06)

Main figures placed in the text for editing (`paper/pass21_changelog.md`; layout only): `check_ledger.py` on the workstation: OK, 0
failures; `check_tests.py --base 95f44c4 --src paper/tools`: OK, no WARN; tracked PDF 64 pages and clean PDF 54 pages built with
tectonic from the saved zip, 13 of 13 figures, no failing log class; main-text pages of both PDFs viewed.

## 13. Checks of Pass 22 (2026-11-06)

Wordiness cut in the main text, content kept (`paper/pass22_changelog.md`): `check_ledger.py` on the workstation: 1,122 values
re-read, 0 failures (pass22_numbers.csv re-points 5 rows); `check_tests.py --base 93a209c --src paper/tools`: OK, no WARN; tracked
PDF 63 pages and clean PDF 54 pages built with tectonic from the saved zip, 13 of 13 figures, no failing log class; main-text pages
of both PDFs viewed.


## 14. Journal manuscript for BMC Bioinformatics (branch manuscript-bmc, 2026-11-11)

`paper/manuscript/main.tex` (manuscript, Springer Nature template) and `paper/manuscript/supplement.tex` (Additional file 1) are
written from `paper/outline_clean.tex` and the files in `paper/supp/`; the conversion left `paper/outline.tex` and
`paper/outline_clean.tex` unchanged (Pass 31 later edits both). `paper/manuscript/CHANGES.md` lists every change and the check
results; `paper/manuscript/BMC_GUIDELINES.md` holds the journal rules read from the live pages. Commands, from the repository
root, with the Python that has pandas and pytest:

```
python paper/tools/biology_check_table.py             # Pass 31: res5_biology.json, tools at their placement setting
python paper/tools/pass31_edits.py                    # Pass 31 text (from 0371830); then python paper/tools/accept_changes.py
python paper/manuscript/build.py                      # both PDFs in paper/manuscript/build/bundle/, sources zip, build receipt
python paper/tools/abstract_words.py --tex paper/manuscript/main.tex
python paper/manuscript/check_conversion.py           # numbers per paragraph before and after, forbidden strings, structure
python paper/tools/make_manuscript_ledger.py          # rewrites paper/manuscript_numbers.csv
python paper/tools/check_ledger.py
python -m pytest -q paper/tools
python scripts/check_tests.py --base manuscript-bmc-base --src paper/tools -- paper/tools
```
`build.py` needs tectonic, pdfinfo and pdfimages (see its first lines). Results on commit 268dd2c: build: OK (0 problems, 4 notes);
main.pdf 32 pages with 4 of 4 images, supplement.pdf 27 pages with 10 of 10; abstract 330 words;
135 passed in 18.26s; ledger check: OK;
check_tests: OK (every changed --src line and branch is tested; no redundant new tests; base manuscript-bmc-base).
Both documents were also built with tectonic from the saved sources zip in an empty folder, and every page was viewed.
Results after Pass 31 (`paper/pass31_changelog.md`): build: OK (0 problems, 4 notes); main.pdf 32 pages with 4 of 4 images,
supplement.pdf 27 pages with 10 of 10; abstract 330 words; conversion checks: OK (0 problems); 142 passed in 18.95s;
check_tests: OK (every changed --src line and branch is tested; no redundant new tests; base 0371830); ledger check: OK
(five rows of `paper/pass24_numbers.csv` read the preserved earlier summary `res5_biology_all_settings.json`; see the change log).
Both documents and both outline PDFs were built again with tectonic from the saved source zips in empty folders; the changed
pages were viewed (main.pdf pages 10 and 14; supplement.pdf pages 7, 8 and 19; tracked outline pages 14 and 37).
Results after Pass 32 (`paper/pass32_changelog.md`; shorter text, same content): main text 5,358 -> 5,155 words, abstract 330 -> 329, supplement prose 6,252 -> 6,173; the commands above were re-run and their last lines are in the change log.

## 15. Pass 35 (2026-11-12): the Scanorama fit with 80 neighbours on ATAC large

The paper now reads the sweep analysis `$D/sweep_analysis_final_20261112` and the biology check
`$D/biology_check_20261112_scanorama_l80/run` (5.2, 5.2b, 5.5). Change log: `paper/pass35_changelog.md`. Commands of this pass, from
the repository root with the paper-tools Python (in this order):
```
python paper/figure_scripts/copy_sweep_tables.py                    # copies in paper/figure_data, lines of figure_data/MANIFEST.sha256
python paper/tools/first_crossing_strength.py                       # byte-identical
python paper/tools/label_transfer_first_crossing.py                 # byte-identical
python paper/figure_scripts/prep_supp_figure_data.py                # sensitivity_ranks.csv identical; metric_scores.csv 3,481 rows
python paper/tools/biology_check_table.py                           # res5_biology.json, res5_biology_all_settings.json
python paper/tools/pareto_frontier.py; python paper/tools/res3_curve_numbers.py; python paper/tools/res2_seed_noise.py
python paper/tools/placement_components.py                          # Pass 36: placement_components.json (batch and biology scores against plain scVI, 33 and 14 of 36)
python paper/tools/res5_label_transfer.py; python paper/tools/collapse_common_range.py   # all byte-identical
python paper/tools/make_supp_supp-methods.py --collect && python paper/tools/make_supp_supp-methods.py   # Tables S1 (same), S2, S4, S5
python paper/tools/make_supp_supp-records.py collect                # supp-records_facts.json
python paper/tools/make_supp_tables.py --check-table4               # Tables S6, S7, S15 after Table S14 was edited by hand; prints reproduced
python paper/figure_scripts/fig4.py                                 # the placement figure (main Figure 5 then, Figure 6 since Pass 37); figS1, figS4 and figS5 were redrawn too, with identical PNGs
python paper/tools/make_manuscript_ledger.py; python paper/tools/check_ledger.py
python -m pytest -q -p no:cacheprovider paper/tools
python scripts/check_tests.py --base 6c18b74 --src paper/tools -- paper/tools
python paper/manuscript/check_conversion.py; python paper/manuscript/build.py
```
Not rerun in Pass 35 (scvi-api environment, penalty-only data the new fit cannot change; the lead reruns them and compares
hashes): `$SCVI_PY paper/figure_scripts/prep_label_transfer_types.py --jobs 8` (expected `label_transfer_types.csv` sha256
c6384156009d...). Results are in the change log.

## 16. Pass 37 (2026-11-12): main Figure 5, downstream biology

New main Figure 5 (label transfer and the direct biology checks as differences from plain scVI); the placement figure becomes
Figure 6; Supplementary Figure S3 keeps only its per-cell-type panel. No data or analysis changed. Change log:
`paper/pass37_changelog.md`. Commands of this pass, from the repository root with the paper-tools Python (in this order):
```
python paper/figure_scripts/figS3.py                                # figS3.png/.pdf (one panel); figS3_values.csv byte-identical
python paper/tools/check_ledger.py; python paper/manuscript/check_conversion.py
python -m pytest -q -p no:cacheprovider paper/tools
python scripts/check_tests.py --base 9240c1f --src paper/tools paper/figure_scripts -- paper/tools
python paper/manuscript/build.py
```


## 16. Pass 40 (2026-11-16): main figures at the tuned strength

Change log: `paper/pass40_changelog.md`. From the repository root, with the paper-tools Python:
```
python paper/tools/biology_check_table.py        # res5_biology.json (unchanged), res5_biology_all_settings.json, res5_biology_tuned.json (new)
bash paper/figure_scripts/make_figures.sh        # Pass 42: fig1, fig2_methods, fig_scores, fig4, fig5_strong, fig2 (supplement); figures MANIFEST
python -m pytest -q paper/tools
python paper/manuscript/check_conversion.py
python paper/tools/check_ledger.py               # now also reads paper/pass40_numbers.csv
python paper/manuscript/build.py
```
The points files (fig4_points.csv, fig5_strong_points.csv, figS7_points.csv) and res5_biology_tuned.json are listed in
`paper/figure_data/MANIFEST.sha256`.

## Pass 42: main figures redrawn (branch redraft-figures)
Main Figures 1-5 are fig1.png, fig2_methods.png, fig_scores.png, fig4.png and fig5_strong.png; the scripts and the tables they write are listed in paper/figure_data/README.md. fig3.png, fig6.png and fig_downstream.png (and their scripts, tests and points files) were removed; paper/manuscript/main.tex still cites some of them until the text pass.
