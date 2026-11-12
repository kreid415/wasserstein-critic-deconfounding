# Pass 35 (2026-11-12): the Scanorama fit with 80 neighbours on ATAC large added

Base commit 6c18b74 (branch manuscript-bmc). One baseline fit had been missing: Scanorama with 80 neighbours on `atac_large`. The
first attempt stopped in Scanorama 1.7.4's gene-expression correction step (`correct_scanpy`), which overflowed 32-bit indices
and does not feed the embedding. On 2026-11-11 it was fitted with Scanorama's embedding-only call (`scanorama.integrate_scanpy`;
fit code 65c9beb on branch scanorama-l80-rerun, option `--scanorama-embedding-only`), after the same call reproduced two saved
Scanorama embeddings bit for bit (`atac_small` with 80 neighbours, `atac_large` with 2), and scored with the scorer of the other
baseline rows (10a1ca5). Record: `$D/scanorama_l80_rerun_20261112/RUN_RECORD.md`. The sweep analysis and the direct biology check
were then repeated with the same code and this one row added:
- sweep analysis `$D/sweep_analysis_final_20261112` (sweep-paper 3280bd4, analysis code equal to 8595a16's; `--require-baselines`),
- biology check `$D/biology_check_20261112_scanorama_l80/run` (code 8073db6, same first-crossing strengths, 784 fits).

`$D` = `/home/kendall/experiment_data/wasserstein-critic-deconfounding`. The 2026-11-05 and 2026-11-09 folders are unchanged
(older ledger rows and `paper/tools/pass9_fill.py` read them). The lead's decisions of the task brief were followed; places where
this pass did less or other are in the last section.

## 1. What moved

Every value below was read from the new copies (or files generated from them) and is re-read by `paper/pass35_numbers.csv`; the
old values are those of commit 6c18b74 (and of the kept copies in `paper/figure_data/before_scanorama_l80/`).

| Where | Item | Old | New |
|---|---|---|---|
| Supplementary Note 8 | baseline fits | "Of 448 planned baseline fits, 447 were scored and none failed" | "All 448 planned baseline fits were scored and none failed" |
| Supplementary Note 8 | the missing fit | "Scanorama with 80 neighbours on ATAC large encountered a memory or 32-bit index error and is reported missing. Its absence reduces the eligible placement settings." | "Scanorama with 80 neighbours on ATAC large was fitted with Scanorama's embedding-only call, because its gene-expression correction step, which does not feed the embedding, exceeded a 32-bit index limit; the same call reproduced two other saved Scanorama embeddings bit for bit." |
| Supplementary Note 10 | analysis choices | "Baselines retained their own seeds and entered despite one missing setting." | "Baselines retained their own seeds." |
| Supplementary Note 11 | baseline fits | 447 of 448 planned fits | all 448 planned fits |
| Supplementary Note 11 | fits of the biology check | 783 | 784 |
| Supplementary Note 12 | fits of the biology check | 783 | 784 |
| Supplementary Note 12 | Scanorama's placement setting | 40 neighbours, and 80 on ATAC small | 40 neighbours on pancreas and the two immune tasks and 80 on lung and the two ATAC tasks |
| Supplementary Note 12 | Scanorama, mean purity difference over every scored setting | $-0.049$ (6 settings on ATAC large) | $-0.050$ (7) |
| Supplementary Note 12 | Scanorama, purity difference at one setting | $-0.058$ | $-0.059$ |
| Supplementary Table S2, Part D | fits of Harmony, Scanorama, PCA | 127 | 128 |
| Supplementary Table S4 | Scanorama scored; All scored | 55; 447 | 56; 448 |
| Supplementary Table S4 | caption | "Missing: 1 of Scanorama on ATAC large." | "Missing: none." |
| Supplementary Table S5 | Scanorama on ATAC large; Scanorama All | 6 of 7; 55 of 56 | 7; 56 |
| Supplementary Table S5 | Baselines, all: ATAC large; All | 55 of 56; 447 of 448 | 56; 448 |
| Supplementary Table S5 | caption | "Scanorama with 80 neighbours on ATAC large could not be fitted." | sentence removed (in `make_supp_supp-methods.py`) |
| Supplementary Table S7 (unconditioned decoder) | Scanorama, lung; ATAC large | 0.598 (0.600); 0.510 (0.522) | 0.600 (0.600); 0.511 (0.522); count of tasks above plain scVI unchanged, 2 (2) |
| Supplementary Table S10 | Scanorama purity diff.; rare purity diff.; rare recall diff.; marker Jaccard; Jaccard diff. | $-0.058$; $-0.089$; $-0.092$; 0.387; $-0.012$ | $-0.059$; $-0.089$; $-0.092$; 0.389; $-0.010$ |
| Supplementary Table S10 | caption | "Direct biology check (exploratory; rules written after ...)" | "Direct biology check (rules written after ...)" (rule SI-122) |
| Supplementary Table S14 | Scanorama, lung; ATAC large | 0.598 (0.600); 0.510 (0.522) | 0.600 (0.600); 0.511 (0.522) |
| Supplementary Table S14 | caption | "Scanorama lacks its 80-neighbour setting on ATAC large." | sentence removed |
| Figure 5 (`fig4.png`, `fig4.pdf`) | Scanorama marker, lung (batch, biology score) | 0.481, 0.676 | 0.484, 0.678 |
| Figure 5 | Scanorama marker, ATAC large | 0.518, 0.504 | 0.517, 0.508 |

Values behind the table (batch-conditioned decoder; `transfer_strength.csv`): Scanorama's transferred setting moved from 40 to 80
neighbours on atac_large, lung, sim1 and sim2 (both decoders) and stayed 40 on pancreas, immune and immune_hum_mou and 80 on
atac_small; its selection score minus plain scVI's is now $-0.0446$ on atac_large and $-0.0861$ on lung (was $-0.0462$ and
$-0.0881$), so it still scores below batch-conditioned plain scVI on all six real tasks. The 128 other rows are identical.

Not changed, checked against the new files:
- Main text (`main.tex`): no change. "At their transferred settings they did so on 1, 0 and 1 of the six real tasks" (Harmony,
  Scanorama, sysVI: 1, 0, 1), "at most one", and "At each tool's default size, Harmony and Scanorama did so on more tasks" (3 and 1)
  still hold; Harmony's $-0.158$ in the direct checks is unchanged; the main text gives no count of fits.
- Supplementary Note 6 and Figure S5: the z-score readings on ATAC large moved (b* by at most 0.0027, biology by at most 0.00097);
  no rank changed in `scaling_check_ranks.csv`, and `figS5.png` is byte-identical.
- Supplementary Note 9, Figure S3, Table S6, Table S15, Table S1: inputs byte-identical (label transfer uses no Harmony or Scanorama
  fit); Tables S6, S15 and S1 regenerated identical.
- Table S10 rows other than Scanorama, Note 12's sysVI, Harmony and PCA values, and the penalty rows: identical.

## 2. Files

Copies updated in place in `paper/figure_data/` (decision 1) by the new `paper/figure_scripts/copy_sweep_tables.py` (constant `SWEEP`;
`BIO` for the biology check): `paper_numbers.json`, `baseline_points.csv` (2 rows added), `transfer_strength.csv`; in
`biology_check_first_crossing/`: `biology_check.json`, `summary.md`, `MANIFEST.sha256`, `tables/atac_large_{confusion,fit_types,fits}.csv`
(rows added for Scanorama at 80 neighbours only), `tables/summary.csv` (1 row added), `tables/summary_by_method.csv` (Scanorama row).
Each source file is checked against its run's own `MANIFEST.sha256` before it is copied. Copied again and byte-identical:
`curves.csv`, `single_methods.csv`, `ranking_pairs.csv`, `low_signal_pairs.csv`, `label_transfer_curve.csv`, `secondary.csv`,
`label_transfer_nearest_any_crossing.csv` and the other biology tables. `best_of_k.csv`, `best_of_k_real_mean.csv` and
`placement_summary.csv` stay the 2026-11-05 copies (removed analysis; the script copies them from that run, so they stay
reproducible). No manuscript table, figure or note reads any of the three (checked: no figure or table script reads them since
Pass 23; `figure_data/README.md`).

Derived and rebuilt: `metric_scores.csv` (3,480 -> 3,481 rows), `res5_biology.json` (Scanorama row), `res5_biology_all_settings.json`
(Scanorama purity), `scaling_check_ranks.csv` (12 z-score rows of atac_large), `supp_methods/` (re-collected: `baseline_coverage.csv`,
`manifest.tsv`, `settings.csv`, `sources.json`, `MANIFEST.sha256`; `tasks.csv` and the scib files identical),
`paper/supp/supp-records_facts.json` (re-collected: `baseline_rows_missing` empty; Scanorama on atac_large 7 of 7, commits 10a1ca5
and 65c9beb, score dates 2026-11-03 and 2026-11-11). Rebuilt byte-identical: `first_crossing_strength.csv` (sha256 eff8231f...),
`label_transfer.csv`, `sensitivity_ranks.csv`, `pareto_frontier*`, `res2_seed_noise.json`, `res3_curve_numbers.json`,
`res5_label_transfer.json`, `collapse_common_range.*`.

Kept copies, `paper/figure_data/before_scanorama_l80/` (byte-identical to commit 6c18b74; README section): `transfer_strength.csv`,
`biology_check_first_crossing/tables/summary.csv` and `summary_by_method.csv`, `res5_biology.json`, `res5_biology_all_settings.json`,
`supp_methods/baseline_coverage.csv`, `supp_methods/manifest.tsv`, `README.md`.

Scripts whose folder constant moved to the 2026-11-12 run: `prep_supp_figure_data.py` (also the count 3,480 -> 3,481 as `N_SCORED`),
`prep_label_transfer_types.py` (not rerun, section 6), `label_transfer_first_crossing.py`, `make_supp_supp-methods.py` (and the
Table S5 caption sentence), `make_supp_supp-records.py` (`SWEEP_DIR`; the environment export `SWEEP_ENV` is still read from the
2026-11-05 folder, which the new run's record names as its environment). `copy_supp_inputs.sh` now runs `copy_sweep_tables.py`;
`make_supp_figures.sh` step 1 runs it too.

Figures: `fig4.py` redrawn (`fig4.png` and `fig4.pdf` changed; manifest lines rewritten). `figS1.py`, `figS4.py`, `figS5.py` and
`figS9.py` were also run: their PNG files are byte-identical; the PDFs of S1, S4 and S5 differed only in the creation time stamp that
the committed PDFs carry (the scripts now write none), so the committed PDFs were restored. Not rerun (inputs byte-identical): fig1-3,
figS2, figS3, figS6-figS8.

## 3. Checks and tests changed (exactly)

- `paper/manuscript/check_conversion.py`, check 2 (decision 4): was "tableS10.tex equals the Table S10 float of outline_clean.tex";
  now the same number of lines, every line equal to the outline's except the caption (`\caption{Direct biology check (`) and the
  Scanorama row (`Scanorama & -- & `), which must still start that way. Comment in the function says why. Tested in
  `test_pass35.py`.
- `paper/tools/test_supp_methods.py::test_tables_reproduce_the_committed_tables`: the printed-text lines `"448 & 447"`,
  `"1 of Scanorama on ATAC large"`, `"... 6 of 7 ... 55 of 56"` and `"447 of 448"` now read `"448 & 448"`, `"Missing: none."`,
  `"Scanorama & -- & 7 & 7 & 7 & 7 & 7 & 7 & 7 & 7 & 56 \\"` and `"& 56 & 448 \\"` (comment with date and reason); the old strings
  are still asserted, on Tables S4 and S5 built from the kept copies `before_scanorama_l80/supp_methods/`.
- `paper/tools/test_pass24_biology.py::test_biology_summary_and_printed_s10`: the frozen outline's Table S10 rows are compared with
  `summarize()` of the kept data (fixture `figure_data_before_l80`), and the current rows must be in `paper/supp/tableS10.tex`.
- `paper/tools/test_pass24_edits.py::test_pass24_script_reproduces_the_committed_files`: `biology_check_table.summarize` is patched
  to read the kept data before `pass24_edits.py` runs (the script is unchanged).
- `paper/tools/test_pass31_edits.py::test_pass31_script_reproduces_the_committed_files`: `DATA` and `summarize` of
  `pass31_edits` and `biology_check_table` are patched to the kept data (the script is unchanged); the first expected stop must now
  name `harmony` (with the current data the script stopped earlier, on Scanorama's lung setting, which would have hidden the check).
- `paper/tools/test_pass31_edits.py::test_placement_reading_uses_only_the_placement_rows`: parametrized; `before=True` runs the
  old test on the kept data with the first author's list `PLACED`; `before=False` runs it on the current data with `PLACED_L80`
  (Scanorama at 80 on lung and both ATAC tasks) and checks the current `res5_biology_all_settings.json`. `copy_inputs` takes the data
  folder as an argument.
- `paper/tools/test_pass27_edits.py::test_placement_figure_files_are_figure_4`: the byte identity with the former `fig5.png` is
  checked on `fig4.png` of commit 6c18b74 (the file is redrawn now); the current file is checked against the manifest as before.
- `paper/tools/test_supp_records.py::test_collect_and_render_synthetic`: the synthetic environment export is written to
  `SWEEP_ENV` instead of under `SWEEP_DIR`.
- New: `paper/tools/conftest.py` (session fixture `figure_data_before_l80`: a temporary `paper/figure_data` with the kept files in
  place); `paper/tools/test_pass35.py` (two tests: `copy_sweep_tables.copy`/`pin` and the relaxed Table S10 check).
- No test was deleted. `test_supp.py` failed until Table S14 was edited (it compares the generated cells with the hand-kept table)
  and passes now unchanged.

## 4. Ledgers

- New `paper/pass35_numbers.csv`, 42 rows, in `LEDGERS` of `check_ledger.py` before `manuscript_numbers.csv`: every number of the
  table above (Notes 8, 11, 12; Tables S2, S4, S5, S7, S10, S14), the main-text count 0 for Scanorama (P35_36, unchanged), and a
  recomputation of Table S10's Scanorama purity straight from `summary.csv` (P35_28a to P35_28d and P35_28: $-0.059$). 20 rows
  supersede the rows whose anchors the new text replaced: P30-0149, P30-0159, P30-0476, P30-0480, P30-0494, P30-0507, P31_12 to
  P31_16, P31_26, P31_27, P31_34, P31_36 to P31_39.
- Rows whose value changed now read the kept copies (precedent of Passes 24 and 31): SM8_43, SM8_44 (`supp-methods_numbers.csv`),
  P30-0158, P30-0159 (`pass30_numbers.csv`), P24B0286 (`pass24_numbers.csv`), P31_12, P31_15, P31_16, P31_26, P31_34, P31_38
  (`pass31_numbers.csv`); and the three rows that read the README sentence on the fit that could not be made, P23B16, SA7_38,
  P30-0297. `pass30_numbers.csv` was edited byte for byte: it has CRLF between rows and LF inside nine quoted regex fields, which a
  text editor would have changed.
- `python paper/tools/make_manuscript_ledger.py`: `manuscript_numbers.csv` unchanged.
- Rows reading `$D/sweep_analysis_final_20261105/...` (old run) still pass and stay as records of that run.

## 5. Check results (final tree)

| Command | Result |
|---|---|
| `python paper/tools/check_ledger.py` | `ledger check: OK` (pass35: 42 values re-read, 0 failures) |
| `python paper/manuscript/check_conversion.py` | `conversion checks: OK (0 problems)`; main.tex is unchanged, so its number listing is that of the base commit |
| `python paper/tools/make_supp_supp-methods.py --check` | `tables: identical` |
| `python paper/tools/make_supp_supp-records.py --check` | exit 1, `paper/supp/note10.tex: no generated block 'timeline'`: the same at 6c18b74 (section 6) |
| `python paper/tools/make_supp_tables.py --check-table4` | `placement table (tab:4) reproduced: 13 rows, 78 cells identical` |
| `python paper/tools/abstract_words.py --tex paper/manuscript/main.tex` | 289 words (limit 350), unchanged |
| `python -m pytest -q -p no:cacheprovider paper/tools` | `145 passed` (142 before; +1 parametrized case, +2 tests) |
| `python scripts/check_tests.py --base 6c18b74 --src paper/tools -- paper/tools` | `check_tests: OK (every changed --src line and branch is tested; no redundant new tests; base 6c18b74)`, no WARN |
| `sha256sum -c` of `paper/figure_data/MANIFEST.sha256` | all OK (run with the file's names prefixed by `paper/figure_data/`, as `cd` is not available to this pass) |
| `python paper/manuscript/build.py` | `build: OK (0 problems, 9 notes)` (the same notes as Pass 34); main.pdf 34 pages, 5 of 5 images; supplement.pdf 27 pages, 9 of 9 images; the new sentences found in the text of supplement pages 5, 8, 9, 11 and 19, and no "exploratory", "could not be fitted", "lacks" or "783" |

## 6. Left for the lead, and pre-existing problems

- Rerun with the scvi-api interpreter and compare hashes: `$SCVI_PY paper/figure_scripts/prep_label_transfer_types.py --jobs 8`
  (about 15 min; its folder constant now names the 2026-11-12 run; its 120 latents are penalty and plain scVI fits, unchanged).
  Expected: `label_transfer_types.csv` sha256 c6384156009d8efef75d16e6cd745e730d7af126770470b01d1de743c6c649e3 (committed, unchanged).
- `bash paper/figure_scripts/make_supp_figures.sh` and `make_figures.sh` were not run as a whole (no `bash` in this pass); their
  steps were run one by one, except step 3 above.
- `make_supp_supp-records.py --check` has failed since 79e769d (supplement rewrite at the first author's request removed the
  generated tables of Notes 10 and 11); not changed, because making it pass means putting the tables back or weakening the check.
- `paper/MANIFEST.sha256`: this pass rewrote the lines of the files it changed (and the stale `label_transfer_types.csv` line, whose
  current hash `paper/figure_data/MANIFEST.sha256` already records) and added lines for the changed files without one
  (`tableS10.tex`, `tableS14.tex`, the Pass 23, 24, 30, 31 and 35 ledgers). 35 lines, last regenerated in Pass 22 or Res-5 for
  files changed since and not by this pass, still fail: both outlines, Notes 1 to 7 and 9, `note9_table.tex`, `figures.tex`,
  `supp_items.tex`, Tables S1, S6, S8 and S9, the Pass 9, Pass 17 and supp-records ledgers, and the figure files fig1-fig3, fig6,
  figS3 and figS6 (fig5 no longer exists).
- `paper/figures/MANIFEST.sha256`: the `figS9.png` and `figS9.pdf` lines are stale since Pass 34 (the committed files are reproduced
  byte for byte by `figS9.py`); not rewritten here.
- Stale statements outside the paper, not edited: `revision/reviewer_response.md` item 3 ("448 planned and 447 scored"; ledger row
  P17L1 reads the old run record), `paper/change_summary.md` line 26, and the dated records in earlier change logs and
  `paper/manuscript/CHANGES.md`.
- `paper/outline.tex` and `outline_clean.tex` are unchanged; `outline_clean.tex` inputs the supplement files, so a rebuilt outline PDF
  would show the new supplement text. The outline PDFs in `paper/build/` were not rebuilt.
- No lab-notebook entry was written (no notebook in this repository).

## 7. Lead's checks after this pass (2026-11-12)

- The lead's acceptance script (58 items: copies equal to the new runs, the kept old copies present, supplement text and table
  rows against values computed from the new tables, no figure other than Figure 5 changed, frozen files untouched, no test
  deleted, the project's checks and the build) passed on this tree.
- `prep_label_transfer_types.py --jobs 8` was rerun with the scvi-api interpreter: `label_transfer_types.csv` is unchanged
  (sha256 c6384156009d8efef75d16e6cd745e730d7af126770470b01d1de743c6c649e3).
- The data folders of the old and new runs were fingerprinted before and after the pass: unchanged.
- `paper/figures/MANIFEST.sha256`: the two `figS9` lines, stale since Pass 34, were rewritten.
