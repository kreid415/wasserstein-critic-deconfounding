"""Pass 31: in the direct biology check, Harmony, Scanorama and sysVI are read on each real task at their placement setting and PCA
with 10 dimensions (review finding C-01). The generator stops on inconsistent inputs, uses only the placement rows (never a
sensitivity row or the task's own best setting) and keeps the earlier reading for Pass 24; the edit script re-run in a temporary copy
on the text it started from (commit 0371830) reproduces every file it writes, changes the printed text only where the first author
asked, and stops before writing when a value or an old string does not match (run from the repository root:
python -m pytest paper/tools/test_pass31_edits.py)."""
import functools
import json
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))
import biology_check_table as bio  # noqa: E402
from accept_changes import accept  # noqa: E402

START = "0371830"
RESULT = "340c0b4"  # the Pass 31 result; later passes and hand edits change these files, so they are compared with this commit
INPUTS = ["first_crossing_strength.csv", "transfer_strength.csv", "biology_check_first_crossing/biology_check.json",
          "biology_check_first_crossing/tables/summary.csv", "biology_check_first_crossing/tables/summary_by_method.csv",
          "biology_check_first_crossing/tables/lung_fit_types.csv"]
PLACED = {"harmony": dict.fromkeys(bio.REAL, "lam=2,dim=10"), "pca": dict.fromkeys(bio.REAL, "lam=0,dim=10"),  # the first author's
          "scanorama": {**dict.fromkeys(bio.REAL, "lam=40,dim=10"), "atac_small": "lam=80,dim=10"},          # list (Note 12)
          "sysvi": {"atac_small": "lam=1,dim=10", "atac_large": "lam=1,dim=10", "immune": "lam=5,dim=10",
                    "immune_hum_mou": "lam=5,dim=10", "lung": "lam=2,dim=10", "pancreas": "lam=2,dim=10"}}
# Pass 35 (2026-11-12): with the Scanorama fit with 80 neighbours on ATAC large added, Scanorama is placed at 80 on lung and both
# ATAC tasks (Note 12); PLACED stays the list of the data before that fit (figure_data/before_scanorama_l80/)
PLACED_L80 = {**PLACED, "scanorama": {**PLACED["scanorama"], "lung": "lam=80,dim=10", "atac_large": "lam=80,dim=10"}}
SUMMARIZE = bio.summarize
ROWS = [  # Table S10 baseline rows: (all settings, with counts; placement setting)
    (r"scvi-tools adversary (1) & conditioned & $-0.007$ & 0.009 & $-0.001$ & $+0.013$ & 0.398 & $-0.001$ \\",
     r"scvi-tools adversary & conditioned & $-0.007$ & 0.009 & $-0.001$ & $+0.013$ & 0.398 & $-0.001$ \\"),
    (r"scANVI (labels) (1) & -- & $+0.115$ & 0.003 & $+0.069$ & $+0.061$ & 0.390 & $-0.008$ \\",
     r"scANVI (labels) & -- & $+0.115$ & 0.003 & $+0.069$ & $+0.061$ & 0.390 & $-0.008$ \\"),
    (r"sysVI (6) & -- & $-0.040$ & 0.023 & $-0.045$ & $-0.078$ & 0.392 & $-0.007$ \\",
     r"sysVI & -- & $-0.039$ & 0.016 & $-0.062$ & $-0.099$ & 0.393 & $-0.006$ \\"),
    (r"Harmony (7) & -- & $-0.141$ & n/a & $-0.234$ & $-0.330$ & 0.367 & $-0.031$ \\",
     r"Harmony & -- & $-0.158$ & n/a & $-0.197$ & $-0.264$ & 0.370 & $-0.028$ \\"),
    (r"Scanorama (7) & -- & $-0.049$ & n/a & $-0.076$ & $-0.087$ & 0.382 & $-0.017$ \\",
     r"Scanorama & -- & $-0.058$ & n/a & $-0.089$ & $-0.092$ & 0.387 & $-0.012$ \\"),
    (r"PCA (2) & -- & $-0.021$ & n/a & $-0.062$ & $-0.088$ & 0.371 & $-0.028$ \\",
     r"PCA & -- & $-0.045$ & n/a & $-0.118$ & $-0.153$ & 0.374 & $-0.025$ \\")]
CAPTION = (r"Baselines with several settings: mean over settings (number of settings in parentheses; Scanorama has six on the large "
           r"chromatin-accessibility task).",
           r"Harmony, Scanorama and sysVI are read on each task at their placement setting (Supplementary Note 8) and PCA with 10 "
           r"dimensions, so each baseline row is one setting per task.")
HARMONY = (r"Harmony, averaged over its seven settings rather than read at one, differed from batch-conditioned plain scVI by $-0.141$",
           r"Harmony, at its placement setting, differed from batch-conditioned plain scVI by $-0.158$")
TOOLS_NEW = "Harmony, Scanorama and sysVI are read at their placement settings, and PCA with 10 dimensions."
PRINTED = [("(Supplementary Note 10); baselines use every setting.", "(Supplementary Note 10); " + TOOLS_NEW), HARMONY, CAPTION, *ROWS]
PLAIN = {  # the first author's wording of 2026-11-11, edited in place
    "paper/manuscript/main.tex": [("Penalties are read at the label-transfer strengths; baselines use every setting.",
                                   "Penalties are read at the label-transfer strengths; " + TOOLS_NEW), HARMONY],
    "paper/supp/tableS10.tex": [CAPTION, *ROWS],
    "paper/supp/note10.tex": [(r"Supplementary Note 12 compares both readings.",
                               r"Supplementary Note 12 compares both readings. In Supplementary Table~\ref{tab:s10}, the rows for "
                               r"Harmony, Scanorama, sysVI and PCA were first means over every scored setting; after those means had "
                               r"been read, they were changed to one setting per task (Supplementary Note 12).")],
    "paper/supp/note12.tex": [(r"Baselines with several settings are averaged across settings.",
                               r"Harmony, Scanorama and sysVI are reported on each task at their placement setting (Supplementary Note "
                               r"8): $\theta=2$ for Harmony on every real task; 40 neighbours for Scanorama, and 80 on ATAC small; "
                               r"cycle-consistency weight 1 for sysVI on the two ATAC tasks, 5 on the two immune tasks and 2 on lung and "
                               r"pancreas. PCA is reported with 10 dimensions. These four rows were first means over every scored "
                               r"setting, which gave mean purity differences of $-0.040$ (sysVI), $-0.141$ (Harmony), $-0.049$ "
                               r"(Scanorama) and $-0.021$ (PCA); at one setting they are $-0.039$, $-0.158$, $-0.058$ and $-0.045$.")],
}
EDITED = ["paper/outline.tex", *PLAIN]


def committed(rel, commit=START):
    return subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:{rel}"], capture_output=True, text=True, check=True).stdout


def copy_inputs(tmp_path, data=bio.DATA):
    for rel in INPUTS:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(data / rel, tmp_path / rel)
    return pd.read_csv(tmp_path / INPUTS[3]), pd.read_csv(tmp_path / INPUTS[1])


@pytest.mark.parametrize("bad, error, message", [
    ("decoders", AssertionError, r"'harmony', 'lung', \[\["),   # the two decoders' rows of transfer_strength.csv name different settings
    ("missing", AssertionError, r"'harmony', 'lung', 0\)"),     # no summary.csv row at the placement setting
    ("duplicated", AssertionError, r"'harmony', 'lung', 2\)"),  # two rows at the placement setting
    ("purity", AssertionError, r"'harmony', \['lung'\]"),       # no purity difference on one real task
    ("argument", ValueError, "tool_settings"),
])
def test_placement_reading_stops_on_inconsistent_input(tmp_path, bad, error, message):  # test-reason: plants each inconsistency of the placement rule in a copy of the inputs; the runs on the real inputs never reach these stops
    summ, transfer = copy_inputs(tmp_path)
    row = (summ.method == "harmony") & (summ.task == "lung") & (summ.setting == "lam=2,dim=10")
    if bad == "decoders":
        transfer.loc[(transfer.family == "harmony") & (transfer.task == "lung") & (transfer.cond == 1), "lam"] = 4.0
    elif bad == "missing":
        summ = summ[~row]
    elif bad == "duplicated":
        summ = pd.concat([summ, summ[row]])
    elif bad == "purity":
        summ.loc[row, "purity_diff_mean"] = float("nan")
    summ.to_csv(tmp_path / INPUTS[3], index=False)
    transfer.to_csv(tmp_path / INPUTS[1], index=False)
    with pytest.raises(error, match=message):
        bio.summarize(tmp_path, tool_settings="best" if bad == "argument" else "placement")


@pytest.mark.parametrize("before", [True, False])  # Pass 35: the data before and after the Scanorama fit with 80 neighbours on ATAC large
def test_placement_reading_uses_only_the_placement_rows(tmp_path, figure_data_before_l80, before):  # test-reason: known answers from the first author's list of settings, with every other row of the four tools (sensitivity sizes, the task's own best setting) and the best_lam column set to wrong values; also the all-settings reading against the committed Pass 24 file
    data, settings = (figure_data_before_l80, PLACED) if before else (bio.DATA, PLACED_L80)
    assert bio.summarize(data, tool_settings="all") == json.loads((data / "res5_biology_all_settings.json").read_text())
    if before:  # the preserved earlier summary
        assert (data / "res5_biology_all_settings.json").read_text() == committed("paper/figure_data/res5_biology.json")
    summ, transfer = copy_inputs(tmp_path, data)
    placed = summ.apply(lambda r: settings.get(r.method, {}).get(r.task) == r.setting, axis=1)
    other = summ.method.isin(list(settings)) & ~placed
    assert placed.sum() == 24 and (other & ~summ.setting.str.endswith(",dim=10")).sum() > 0
    want = {m: summ[placed & (summ.method == m)] for m in settings}
    assert all(len(w) == 6 and sorted(w.task) == sorted(bio.REAL) for w in want.values())
    cols = [c for c in summ.columns if c.endswith("_mean") or c == "purity_diff_sd"]
    summ.loc[other, cols] = 99.0
    best = transfer.family.map({"harmony": 8.0, "scanorama": 2.0, "sysvi": 50.0})   # fitted 10-dimension settings, never placed
    transfer["best_lam"] = best.fillna(transfer.best_lam)
    summ.to_csv(tmp_path / INPUTS[3], index=False)
    transfer.to_csv(tmp_path / INPUTS[1], index=False)
    rows = {r["method"]: r for r in bio.summarize(tmp_path)["rows"]}
    for m, w in want.items():
        assert rows[m]["settings"] == 1
        assert rows[m]["seed_sd"] == (None if w.purity_diff_sd.isna().all() else pytest.approx(w.purity_diff_sd.mean(), abs=1e-12))
        for c in bio.COLS:
            assert rows[m][c] == pytest.approx(w[c + "_mean"].mean(), abs=1e-12), (m, c)


def test_pass31_script_reproduces_the_committed_files(tmp_path, monkeypatch, capsys, figure_data_before_l80):  # test-reason: runs pass31_edits.py, which no other test runs; catches a hand edit of a file it writes, a file written besides them, a printed change outside the author line and the first author's wording, a value or setting that differs from the generator, struck text that is not the old wording, a line changed without P31, an author line out of place or in an earlier pass's colour, tracked markup in a plain file, and a run that writes after a failed check
    start = {rel: committed(rel) for rel in EDITED}
    for rel, s in start.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(s)
    import pass31_edits as p31

    def before_l80():  # Pass 35 (2026-11-12): the script reads paper/figure_data; it is run on the data it was made from
        old = functools.partial(SUMMARIZE, figure_data_before_l80)
        for module in (p31, bio):                                  # p31 for p31.main(), bio for the run as a script
            monkeypatch.setattr(module, "DATA", figure_data_before_l80)
            monkeypatch.setattr(module, "summarize", old)
    before_l80()
    monkeypatch.setattr(p31, "ROOT", tmp_path)
    monkeypatch.setitem(p31.NEW, "harmony", "-0.157")             # a written value that is not the generator's
    with pytest.raises(AssertionError, match="harmony"):
        p31.main()
    monkeypatch.undo()
    before_l80()
    monkeypatch.setattr(p31, "ROOT", tmp_path)
    (tmp_path / "paper/supp/note10.tex").write_text(start["paper/supp/note10.tex"].replace("compares both readings.", "compares."))
    before = {rel: (tmp_path / rel).read_text() for rel in EDITED}
    with pytest.raises(AssertionError):                           # an old string missing from a supplement note
        p31.main()
    assert {rel: (tmp_path / rel).read_text() for rel in EDITED} == before   # nothing was written
    (tmp_path / "paper/supp/note10.tex").write_text(start["paper/supp/note10.tex"])
    capsys.readouterr()
    monkeypatch.setenv("PASS31_ROOT", str(tmp_path))
    runpy.run_path(str(TOOLS / "pass31_edits.py"), run_name="__main__")
    for rel in EDITED:
        assert (tmp_path / rel).read_text() == committed(rel, RESULT), rel
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()) == sorted(EDITED)
    assert "main text 5493 words (limit 5500)" in capsys.readouterr().out
    # outline: the printed text is the 0371830 text with the author line (directly before the Pass 29 line) and the changes above
    raw, old = committed("paper/outline.tex", RESULT), start["paper/outline.tex"]
    lines = raw.split("\n")
    author = lines[[ln.startswith(r"\definechangesauthor[name={Pass 29}") for ln in lines].index(True) - 1]
    assert author.startswith(r"\definechangesauthor[name={Pass 31}") and "]{P31}% " in author
    assert author.endswith("; change log paper/pass31_changelog.md")
    colours = re.findall(r"^\\definechangesauthor\[name=\{[^}]*\}, color=(\w+)\]\{(\w+)\}", raw, flags=re.M)
    mine = [c for c, i in colours if i == "P31"]
    assert len(mine) == 1 and mine[0] not in {c for c, i in colours if i != "P31"}
    want = accept(old).replace(r"\definechangesauthor[name={Pass 29}", author + "\n" + r"\definechangesauthor[name={Pass 29}")
    for a, b in PRINTED:
        assert want.count(a) == 1, a
        want = want.replace(a, b)
    assert accept(raw) == want
    assert all("P31" in ln for ln in set(lines) - set(old.split("\n")))
    # struck text keeps the old wording: with the P31 changes rejected, the file is the 0371830 file again
    rejected = re.sub(r"\\deleted\[id=P31\]\{([^{}]*)\}", lambda m: m[1], raw.replace(author + "\n", ""))
    rejected = re.sub(r"\\replaced\[id=P31\]\{[^{}]*\}\{([^{}]*)\}", lambda m: m[1], rejected)
    assert rejected == old
    # main.tex and the supplement files: the replacements only, without tracked markup
    for rel, pairs in PLAIN.items():
        s = start[rel]
        for a, b in pairs:
            assert s.count(a) == 1, (rel, a)
            s = s.replace(a, b)
        assert committed(rel, RESULT) == s, rel
        assert not re.search(r"\\(replaced|added|deleted)\b", s), rel
