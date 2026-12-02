#!/usr/bin/env python3
"""Main-text word count as Nature Methods defines it: Introduction (here Background), Results, Discussion and Conclusions,
excluding the abstract, Methods, references, figure legends, tables and the authors' \todo notes. Words are counted with
check_conversion.words (white-space split, LaTeX commands removed). Exit 1 when the count is over --limit."""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "manuscript"))
from check_conversion import strip_comments, words  # noqa: E402

FLOATS = re.compile(r"\\begin\{(figure|table)\*?\}.*?\\end\{\1\*?\}", re.S)
TODO = re.compile(r"\\todo\{(?:[^{}]|\{[^{}]*\})*\}")
COUNTED = ("Background", "Results", "Discussion", "Conclusions")


def section_words(tex):
    src = strip_comments(tex)
    body = src[src.index(r"\section{Background}"):src.index(r"\section*{List of abbreviations}")]
    out = {}
    for part in re.split(r"(?=\\section\{)", body):
        m = re.match(r"\\section\{([^}]*)\}", part)
        if m:
            out[m.group(1)] = words(TODO.sub(" ", FLOATS.sub(" ", part)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tex", default=str(Path(__file__).resolve().parents[1] / "manuscript" / "main.tex"))
    ap.add_argument("--limit", type=int, default=3000)
    a = ap.parse_args(argv)
    sw = section_words(Path(a.tex).read_text())
    total = sum(sw[s] for s in COUNTED)  # KeyError if a counted section is missing
    print(", ".join(f"{k} {v}" for k, v in sw.items()) + f"; main text (Nature Methods definition) {total}; limit {a.limit}")
    return 0 if total <= a.limit else 1


if __name__ == "__main__":  # pragma: no cover  # thin CLI wrapper around main()
    sys.exit(main())
