# Pass 37 (2026-11-12): a main figure for "Downstream biology changes little near matched removal"

Base commit 9240c1f (branch manuscript-bmc). The first author's note on that Results subsection was "this needs a figure". The
lead's decisions: a new main Figure 5 with four panels, each a difference from plain scVI; the placement figure becomes Figure 6;
Supplementary Figure S3 keeps only its per-cell-type panel (its macro-F1 panels would repeat Figure 5a, rule SI-115). No data,
analysis or number in the text changed.

## 1. What was added

`paper/figure_scripts/fig_downstream.py` draws `paper/figures/fig_downstream.png` and `.pdf` (width `WIDTH_IN`, height 6.2 in,
style and colours of `figcommon.py`; no new palette or marker shape, rule SI-119) and writes every plotted value to
`paper/figure_data/fig_downstream_points.csv` (373 rows: panel a 84, b 119, c 85, d 85; columns panel, measure, method, decoder,
task, value, kind).

| Panel | Measure | Source | Black tick |
|---|---|---|---|
| a | label-transfer macro F1 minus plain scVI's, same decoder | `figure_data/label_transfer.csv` (first-crossing fits), the rule of `figS3.py` | median over the real tasks compared at b* (immune with the batch-conditioned decoder, the low-signal pair of `low_signal_pairs.csv`, drawn with a black edge, not in the median) |
| b | neighbourhood purity (`purity_diff_mean`) | `biology_check_first_crossing/tables/summary.csv` via `paper/tools/biology_check_table.task_rows` | mean over the six real tasks |
| c | rare-cell-type purity (`rare_purity_diff_mean`) | same | mean over the four real tasks with rare types (pancreas, lung, immune, human-mouse immune) |
| d | marker-gene Jaccard (`marker_jaccard_diff_mean`) | same | mean over the four real RNA tasks (the same four) |

x positions: the six penalties in their colours, batch-conditioned decoder filled and unconditioned open side by side; in panels
b-d, after a gap, Harmony, Scanorama and sysVI at their placement setting, PCA with 10 dimensions and scANVI (tick label "scANVI
(labels)") in grey, each compared with batch-conditioned plain scVI as in Table S10. Grey zero line in every panel.

`biology_check_table.task_rows(data)` (new function) returns the per-task rows of `summary.csv` behind the placement reading of
Table S10: every method and decoder on the six real tasks, Harmony, Scanorama and sysVI at `placement_setting` and PCA at
`lam=0,dim=10`. `summarize` is unchanged.

The script stops unless:
- for every penalty and decoder and for each of the five tools, the mean over tasks of its points in panels b-d equals the value
  in `res5_biology.json` within 1e-12 (51 comparisons; the penalties' values in that file come from `summary_by_method.csv`, so
  this also checks that the per-task rows give the archived means);
- every panel-a point equals the `diff` of the "macro F1" row of `figS3_values.csv` (written by `figS3.py`) and every panel-a
  median equals the median of those rows over the ranked tasks (exact equality; the file is read with round-trip precision).

The panel-a medians run from -0.0064 to +0.0010 (printed by the script), matching the Results sentence "between $-0.006$ and
$+0.001$"; the panel-b means include -0.0134 (discriminator, batch-conditioned), -0.1581 (Harmony) and +0.1153 (scANVI), the
$-0.013$, $-0.158$ and $+0.115$ of the second paragraph.

The scvi-tools adversary is not drawn (the brief names five tools); its values stay in Table S10 and in the per-type panel of
Supplementary Figure S3.

## 2. Text changes (`paper/manuscript/main.tex`, subsection "Downstream biology changes little near matched removal" only)

- First paragraph: "(Supplementary Figure S3; Supplementary Note 9)" -> "(Figure 5a; Supplementary Note 9; per cell type,
  Supplementary Figure S3)".
- Figure float `[H]` after the first paragraph, comment `% drawn by fig_downstream.py in the figure scripts folder`, label
  `fig:downstream`, legend in the style of the other main legends (panels, filled and open dots, ticks, black edge, grey tools and
  their comparison, grey line; the only number is "four", which the brief asks for).
- Second paragraph: "(Supplementary Table S10; Supplementary Note 12)" -> "(Figure 5b--d; Supplementary Table S10; Supplementary
  Note 12)".
No number or other wording changed.

## 3. Renumbering (placement figure: Figure 5 -> Figure 6)

| File | Line | Change |
|---|---|---|
| `paper/manuscript/main.tex` | 207 | "(Figure 5; Supplementary Table S14)" -> "(Figure 6; ...)" |
| `paper/manuscript/main.tex` | 207 | "raised the biology score in only 14 (Figure 5)" -> "(Figure 6)" |
| `paper/manuscript/main.tex` | 214 | `\label{fig:5}` -> `\label{fig:6}` (no `\ref` used either label) |
| `paper/manuscript/check_conversion.py` | 10, 141 | first mentions Figure 1 to Figure 6 |
| `paper/REPRODUCE.md` | 149-151 | manuscript numbering: Figure 5 = fig_downstream.png, Figure 6 = fig4.png; S3 one panel |
| `paper/REPRODUCE.md` | 310 | Pass 35 command comment: "the placement figure (main Figure 5 then, Figure 6 since Pass 37)" |
| `paper/figure_scripts/make_figures.sh` | 2-3 | header names fig_downstream and the numbering |
| `CONSTRAINTS.md` | 651 | SI-131: dated note "updated: 2026-11-12 · Pass 37" with the new figure list; the rule text kept |

Searched with `grep -rn "Figure 5"` and `grep -rn "fig:5"`. Not changed, because they record what the number was at the time:
earlier change logs (`paper/pass*_changelog.md`), the Pass 34 and Pass 35 entries of `paper/manuscript/CHANGES.md` (lines 585 and
602), the Pass 27 line of `make_figures.sh`, the docstrings of `fig4.py` and `figcommon.py` (other figure scripts, not to be
edited), the frozen outlines, `revision/`, `notebooks/` and the drafts folders. No supplement file and no test named the
placement figure's number. `paper/figure_data/README.md` named no main figure number that meant the placement figure.

## 4. Supplementary Figure S3

- `figS3.py` draws only the per-cell-type heat maps (former panel c, now one panel without a letter); panels a and b and their
  legend are removed, and the figure is 1.28 in shorter. It still writes `figS3_values.csv` with the macro-F1 rows, byte for byte as
  before (sha256 43ccad7ecaf2...), because Figure 5a is checked against them.
- Legend in `paper/supp/figures.tex` rewritten for the one panel, ending "The per-task differences in macro F1 are in Figure 5a."
- No supplement sentence cited "Supplementary Figure S3a" or "S3b" (the two citations in Notes 9 and 12 are to the per-type F1,
  which S3 still shows); none changed.

## 5. Tests

- New `paper/tools/test_fig_downstream.py`, one test with two cases: the good case runs the script on copies of its six inputs
  in a temporary folder and checks that the points file equals the committed one, that the summary ticks are the Table S10 means
  (from `res5_biology.json`) and the medians of the macro-F1 rows of `figS3_values.csv`, and the row counts per panel; the bad case
  adds 1e-9 to one value of `res5_biology.json` and checks that the script stops with an AssertionError naming `purity_diff`.
- `paper/tools/test_pass24_biology.py::test_figs3_reads_rebuilt_types_and_renders`: 9 -> 7 axes, heat maps are axes 0-5; the check
  of the drawn medians moved to the new test (it now checks Figure 5a); added a check that the rewritten `figS3_values.csv` is byte
  for byte the committed one. No test deleted.

## 6. Manifests and documents

- `paper/figures/MANIFEST.sha256`: new lines `fig_downstream.png` 17cdb238e21a..., `fig_downstream.pdf` 1467bc551ca9...; rewritten
  `figS3.png` b443f8e83d40..., `figS3.pdf` 497701c4d3e4....
- `paper/figure_data/MANIFEST.sha256`: new line `fig_downstream_points.csv` 680d1179099c....
- `paper/MANIFEST.sha256` (older top-level list): only the lines of the six files of this pass that it lists were rewritten
  (`figure_data/README.md`, `figure_data/MANIFEST.sha256`, `figures/figS3.png`, `figures/figS3.pdf`, `figures/MANIFEST.sha256`,
  `supp/figures.tex`); its other lines are as before (several were already out of date, see the Pass 35 change log).
- `paper/REPRODUCE.md`: section 16 (commands of this pass) and section 5.6 numbering; `paper/figure_scripts/make_figures.sh` runs
  `fig_downstream.py` after fig1-fig4; `paper/figure_data/README.md`: rows for `fig_downstream_points.csv` and the changed use of
  `figS3_values.csv`; `paper/manuscript/CHANGES.md`: Pass 37 entry.

## 7. Checks run and results

| Check | Result |
|---|---|
| `python paper/figure_scripts/figS3.py` | `figS3: saved; text overlaps: []`; rerun leaves `git status` empty |
| `python paper/figure_scripts/fig_downstream.py` | `fig_downstream: saved; text overlaps: []`; all asserts pass; rerun leaves `git status` empty (PNG, PDF and CSV byte-reproducible) |
| Figures viewed | `fig_downstream.png` and `figS3.png` read as images: no overlapping text; main.pdf page 21 viewed: Figure 5 and its legend on one page |
| `python paper/tools/check_ledger.py` | `ledger check: OK` |
| `python paper/tools/make_manuscript_ledger.py` | run; `paper/manuscript_numbers.csv` unchanged |
| `python paper/manuscript/check_conversion.py` | `conversion checks: OK (0 problems)`; first mentions Figure 1 to Figure 6; no new number |
| `python -m pytest -q -p no:cacheprovider paper/tools` | `148 passed` |
| `python scripts/check_tests.py --base 9240c1f --src paper/tools paper/figure_scripts -- paper/tools` | `check_tests: OK (every changed --src line and branch is tested; no redundant new tests; base 9240c1f)`, no WARN |
| `python paper/manuscript/build.py` | `build: OK (0 problems, 10 notes)`; main.pdf 36 pages, 6 of 6 images; supplement.pdf 27 pages, 9 of 9 images. The first build, with the figure 7.0 in high, failed (overfull vbox 12.9 pt at the figure); 6.2 in fits |
| manifests | every line of `paper/figures/MANIFEST.sha256` (31) and `paper/figure_data/MANIFEST.sha256` (67) matches its file |
