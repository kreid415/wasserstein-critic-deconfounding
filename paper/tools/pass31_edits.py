"""Pass 31 edits (2026-11-11, tracked id P31): in the direct biology check, Harmony, Scanorama and sysVI are read on each real task
at their placement setting and PCA with 10 dimensions, not averaged over every scored setting (review finding C-01; the first
author's choice "Re-read tools at one setting (Recommended)"). No new fits: paper/tools/biology_check_table.py reads the stored
per-setting values; the numbers the new text prints are in paper/pass31_numbers.csv.
- paper/outline.tex, as tracked changes (id P31): Methods (direct biology check), Res-5 (Harmony's purity difference), the Table S10
  caption and its six baseline rows (cell by cell, track_row of pass24_edits.py). Where a change falls inside the markup of an
  earlier pass, the P31 markup sits inside that pass's new text, as in Passes 26 to 29.
- paper/manuscript/main.tex, paper/supp/tableS10.tex, note10.tex and note12.tex, without tracked markup.
Change log paper/pass31_changelog.md. It starts from the text committed at 0371830; every old string must occur exactly once, the
values and settings written here must equal what the generator and transfer_strength.csv give, and the main text must stay within
the limit of Pass 24 (5,500 words), or the script stops before it writes anything.
Run from the repository root:  python paper/tools/pass31_edits.py   (PASS31_ROOT overrides the root of the edited files)
Then: python paper/tools/accept_changes.py"""
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from biology_check_table import DATA, REAL, TOOLS, placement_setting, summarize, table_lines  # noqa: E402
from pass24_edits import MAIN_LIMIT, budget, track_row  # noqa: E402

ROOT = Path(os.environ.get("PASS31_ROOT") or Path(__file__).resolve().parents[2])

OLD = {"sysvi": "-0.040", "harmony": "-0.141", "scanorama": "-0.049", "pca": "-0.021"}  # mean purity difference over all settings
NEW = {"sysvi": "-0.039", "harmony": "-0.158", "scanorama": "-0.058", "pca": "-0.045"}  # at the placement setting
SETTINGS = {"harmony": dict.fromkeys(REAL, 2), "scanorama": {**dict.fromkeys(REAL, 40), "atac_small": 80},
            "sysvi": {"atac_small": 1, "atac_large": 1, "immune": 5, "immune_hum_mou": 5, "lung": 2, "pancreas": 2}}

AUTHOR = (r"\definechangesauthor[name={Pass 31}, color=darkgray]{P31}% Harmony, Scanorama, sysVI and PCA read at one setting in the "
          r"direct biology check (Methods, Res-5, Table S10); change log paper/pass31_changelog.md" + "\n")
TOOLS_SENTENCE = "Harmony, Scanorama and sysVI are read at their placement settings, and PCA with 10 dimensions"
CAPTION_OLD = (r"Baselines with several settings: mean over settings (number of settings in parentheses; Scanorama has six on the large "
               r"chromatin-accessibility task).")
CAPTION_NEW = (r"Harmony, Scanorama and sysVI are read on each task at their placement setting (Supplementary Note 8) and PCA with 10 "
               r"dimensions, so each baseline row is one setting per task.")
PAIRS = [  # (old, new) in paper/outline.tex, each old string once; a change inside earlier markup goes inside its new text
    (r"(Supplementary Note 10); baselines use every setting.",                                    # Methods
     rf"(Supplementary Note 10); \replaced[id=P31]{{{TOOLS_SENTENCE}}}{{baselines use every setting}}."),
    (r"Harmony, averaged over its \added[id=P29]{seven }settings\added[id=P29]{ rather than read at one}, differed from "     # Res-5
     rf"batch-conditioned plain scVI by ${OLD['harmony']}$",
     r"Harmony, \replaced[id=P31]{at its placement setting}{averaged over its }\added[id=P29]{\deleted[id=P31]{seven }}"
     r"\deleted[id=P31]{settings}\added[id=P29]{\deleted[id=P31]{ rather than read at one}}, differed from batch-conditioned plain "
     rf"scVI by \replaced[id=P31]{{${NEW['harmony']}$}}{{${OLD['harmony']}$}}"),
    (CAPTION_OLD, rf"\replaced[id=P31]{{{CAPTION_NEW}}}{{{CAPTION_OLD}}}"),                   # Table S10 caption
]
MAIN = [  # paper/manuscript/main.tex
    (r"Penalties are read at the label-transfer strengths; baselines use every setting.",
     rf"Penalties are read at the label-transfer strengths; {TOOLS_SENTENCE}."),
    (rf"Harmony, averaged over its seven settings rather than read at one, differed from batch-conditioned plain scVI by "
     rf"${OLD['harmony']}$",
     rf"Harmony, at its placement setting, differed from batch-conditioned plain scVI by ${NEW['harmony']}$"),
]
NOTE12 = (r"Harmony, Scanorama and sysVI are reported on each task at their placement setting (Supplementary Note 8): $\theta=2$ for "
          r"Harmony on every real task; 40 neighbours for Scanorama, and 80 on ATAC small; cycle-consistency weight 1 for sysVI on the "
          r"two ATAC tasks, 5 on the two immune tasks and 2 on lung and pancreas. PCA is reported with 10 dimensions. These four rows "
          rf"were first means over every scored setting, which gave mean purity differences of ${OLD['sysvi']}$ (sysVI), "
          rf"${OLD['harmony']}$ (Harmony), ${OLD['scanorama']}$ (Scanorama) and ${OLD['pca']}$ (PCA); at one setting they are "
          rf"${NEW['sysvi']}$, ${NEW['harmony']}$, ${NEW['scanorama']}$ and ${NEW['pca']}$.")
SUPP = {  # untracked, in place: path -> [(old, new)]; Table S10 rows are added in main()
    "paper/supp/tableS10.tex": [(CAPTION_OLD, CAPTION_NEW)],
    "paper/supp/note12.tex": [(r"Baselines with several settings are averaged across settings.", NOTE12)],
    "paper/supp/note10.tex": [(r"Supplementary Note 12 compares both readings.",
                               r"Supplementary Note 12 compares both readings. In Supplementary Table~\ref{tab:s10}, the rows for "
                               r"Harmony, Scanorama, sysVI and PCA were first means over every scored setting; after those means had "
                               r"been read, they were changed to one setting per task (Supplementary Note 12).")],
    "paper/manuscript/main.tex": MAIN,
}


def replace_once(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:90])
    return s.replace(old, new)


def check_numbers():
    """The values and settings written above are the generator's (three decimals) and transfer_strength.csv's; returns the
    (old, new) Table S10 rows of the four tools and the two one-setting baselines."""
    transfer = pd.read_csv(DATA / "transfer_strength.csv")
    for method, by_task in SETTINGS.items():
        assert sorted(by_task) == sorted(REAL)
        for task, lam in by_task.items():
            assert placement_setting(transfer, method, task) == f"lam={lam:g},dim=10", (method, task, lam)
    old, new = summarize(tool_settings="all"), summarize()
    for summary, want in ((old, OLD), (new, NEW)):
        got = {r["method"]: f"{r['purity_diff']:.3f}" for r in summary["rows"] if r["method"] in TOOLS}
        assert got == want, (got, want)
    old_rows, new_rows = table_lines(old, counts=True), table_lines(new)
    assert len(old_rows) == len(new_rows) == 20 and old_rows[:14] == new_rows[:14]  # penalties and plain scVI do not change
    return list(zip(old_rows[14:], new_rows[14:]))


def outline(s, rows):
    s = replace_once(s, r"\definechangesauthor[name={Pass 29}", AUTHOR + r"\definechangesauthor[name={Pass 29}")
    for a, c in PAIRS + [(o, track_row(o, n, tag="P31")) for o, n in rows]:
        s = replace_once(s, a, c)
    return s


def main():
    rows = check_numbers()
    text = outline((ROOT / "paper/outline.tex").read_text(), rows)
    n_main, _ = budget(text)
    assert n_main <= MAIN_LIMIT, n_main
    edited = {"paper/outline.tex": text}
    for rel, pairs in {**SUPP, "paper/supp/tableS10.tex": SUPP["paper/supp/tableS10.tex"] + rows}.items():
        s = (ROOT / rel).read_text()
        for a, c in pairs:
            s = replace_once(s, a, c)
        edited[rel] = s
    for rel, s in edited.items():
        (ROOT / rel).write_text(s)
    print(f"main text {n_main} words (limit {MAIN_LIMIT})")


if __name__ == "__main__":
    main()
