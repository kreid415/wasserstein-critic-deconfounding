"""Test of paper/tools/make_manuscript_ledger.py: every re-anchoring rule on a small outline, manuscript and ledger."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_ledger as cl  # noqa: E402
import make_manuscript_ledger as ml  # noqa: E402

OUTLINE = r"""\hd{Abstract}{x}
\textbf{Results:} rate 0.213 in the abstract.
\textbf{Keywords:} k
Body: mean rank 2.20 here; 5 tasks; gap 0.025 early and gap 0.025 late; score 0.456 seen; twice 0.700 printed; sum 3.5 shown; more 4.5; short 7.125.
In 44 of the 55 pairs. First meaning 8.125 one and second meaning 8.125 two.
"""
MAIN = r"""\abstract{\textbf{Results:} rate 0.213 in the abstract.}
% a comment with 2.20 that is not printed
The pooled critic had mean rank 2.20 here.
Over 5 tasks the early gap was 0.025 at first.
Filler words keep the two readings apart so that each one has its own surrounding text when the script compares the words near every printed value.
At the end the late gap was 0.025 again.
The score 0.456 was seen once.
First 0.700 printed.
Again 0.700 printed.
The value 10.456 is another number. The sum 3.5 is shown and one more gives 4.5 there.
In 44 of the 55 pairs.
Only the second meaning 8.125 is printed.
x 7.125"""
COLS = "id,location,written,source,selector,fmt,note,supersedes\n"


def repo(tmp_path):
    (tmp_path / "paper/manuscript").mkdir(parents=True)
    (tmp_path / "paper/outline.tex").write_text(OUTLINE)
    (tmp_path / "paper/supp").mkdir()
    (tmp_path / "paper/supp/note1.tex").write_text("elsewhere 2.20\n")
    (tmp_path / "paper/manuscript/main.tex").write_text(MAIN)
    (tmp_path / "paper/n.json").write_text('{"r": 2.2, "five": 5, "g": 0.025, "g2": 0.025, "s": 0.456, "t": 0.213, "h": 0.7, "u": 0.45, "v": 3, "w": 7.125, "c44": 44, "c55": 55, "e": 8.125}')
    row = lambda i, loc, w, key, sel=None, sup="": f'{i},"{loc}",{w},paper/n.json,{sel or "key=" + key},,,{sup}\n'
    (tmp_path / "paper/a.csv").write_text(COLS + row("rank", "paper/outline.tex::mean rank 2.20 here", "2.20", "r")
                                          + row("small", "paper/outline.tex::5 tasks", "5", "five")
                                          + row("early", "paper/outline.tex::gap 0.025 early", "0.025", "g")
                                          + row("late", "paper/outline.tex::gap 0.025 late", "0.025", "g2")
                                          + row("same", "paper/outline.tex::score 0.456 seen", "0.456", "s")
                                          + row("other", "paper/outline.tex::score 0.456 seen", "0.456", "t", "key=s ; x=1")
                                          + row("abs", "abstract:paper/outline.tex::rate 0.213 in", "0.213", "t")
                                          + row("twice", "paper/outline.tex::twice 0.700 printed", "0.700", "h")
                                          + row("inside", "paper/outline.tex::Body", "0.45", "u")
                                          + row("gone", "paper/outline.tex::nothing", "2.20", "r")
                                          + row("supp", "paper/supp/note1.tex::elsewhere 2.20", "2.20", "r")
                                          + row("base", "", "3", "v")
                                          + 'sum,"paper/outline.tex::sum 3.5 shown",3.5,,expr=base + 0.5,,,\n'
                                          + 'more,"paper/outline.tex::more 4.5",4.5,,expr=sum + 1,,,\n'
                                          + row("short", "paper/outline.tex::short 7.125", "7.125", "w")
                                          + row("n44", "paper/outline.tex::In 44 of the 55 pairs", "44", "c44")
                                          + row("n55", "paper/outline.tex::In 44 of the 55 pairs", "55", "c55")
                                          + row("m1", "paper/outline.tex::First meaning 8.125 one", "8.125", "e")
                                          + row("m2", "paper/outline.tex::second meaning 8.125 two", "8.125", "e"))
    (tmp_path / "paper/old.csv").write_text("item,value,source\nan early ledger without locations,1,paper/n.json\n")
    (tmp_path / "paper/b.csv").write_text(COLS + row("later", "", "2.20", "r", sup="gone"))
    return tmp_path


def test_rows_follow_every_rule_and_the_ledger_checks(tmp_path, capsys):
    root = repo(tmp_path)
    assert ml.main([], root, ["paper/old.csv", "paper/a.csv", "paper/b.csv"]) == 0
    out = capsys.readouterr().out
    assert "16 superseding rows" in out and "2 dependency copies" in out
    rows = list(csv.DictReader(open(root / ml.OUT, newline="")))
    by = {r["supersedes"]: r for r in rows if r["supersedes"]}
    assert [(r["id"], r["location"], r["supersedes"]) for r in rows[:2]] == [("base", "", ""), ("sum", "", "")]  # expr= dependencies first
    assert set(by) == {"rank", "small", "early", "late", "same", "other", "abs", "twice", "inside", "sum", "more", "short", "n44", "n55", "m1", "m2"}  # not: gone (superseded), supp
    assert by["rank"]["location"] == "paper/manuscript/main.tex::mean rank 2.20 here"              # old anchor printed once: kept
    assert by["small"]["location"] == "" and "not distinctive" in by["small"]["note"]                 # a small value is never anchored
    assert by["early"]["location"].endswith("::was 0.025 at") and by["late"]["location"].endswith("::was 0.025 again.")  # new anchors
    assert by["abs"]["location"].startswith("abstract:paper/manuscript/main.tex::") and "0.213" in by["abs"]["location"]
    assert by["twice"]["location"] == "" and "more than once" in by["twice"]["note"]                # two equal matches: no location
    assert by["inside"]["location"] == "" and "whole token" in by["inside"]["note"]                 # 0.45 only inside 10.456
    assert by["same"]["location"] == by["other"]["location"] != ""        # one place of the outline, checked from two sources
    assert by["m2"]["location"].endswith("::meaning 8.125 is") and by["m1"]["location"] == "" and "another meaning" in by["m1"]["note"]
    assert by["n44"]["location"] == by["n55"]["location"] == "paper/manuscript/main.tex::In 44 of the 55 pairs"   # anchor kept word for word
    assert by["sum"]["location"] == "paper/manuscript/main.tex::sum 3.5 is"                       # an expr= row keeps its selector
    assert by["more"]["location"].endswith("::gives 4.5 there.")                                    # an expr= row on an expr= row
    assert by["short"]["location"] == "paper/manuscript/main.tex::x 7.125"                          # a short last line is its own anchor
    for k in by:                                                                                    # value, source, selector, fmt copied
        old = next(r for r in csv.DictReader(open(root / "paper/a.csv", newline="")) if r["id"] == k)
        assert [by[k][c] for c in ("written", "source", "selector", "fmt")] == [old[c] for c in ("written", "source", "selector", "fmt")]
    assert cl.main(["paper/old.csv", "paper/a.csv", "paper/b.csv", ml.OUT, "--root", str(root), "--data-root", ""]) == 0
