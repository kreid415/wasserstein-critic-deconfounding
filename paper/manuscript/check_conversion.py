"""Checks of the outline-to-manuscript conversion (standard library only).

Usage, from the repository root:  python paper/manuscript/check_conversion.py
1. Numbers: lists the numbers printed in each paragraph of the outline's main text (paper/outline_clean.tex, Abstract up to the
   supplementary listing, captions and Declarations included) and of paper/manuscript/main.tex (Abstract to the end), then
   prints every distinct value that is new in main.tex or missing from it, with the paragraphs where it occurs.
2. Table S10: paper/supp/tableS10.tex has the lines of the Table S10 float of outline_clean.tex; only its caption and Scanorama
   row may differ in content (since Pass 35, see check_table_s10).
3. Forbidden strings in main.tex and supplement.tex, comments included.
4. Structure of main.tex: first mentions of the main figures (Figure 1 to Figure 7, in order), no list environments, no page
   breaks, keywords, Declarations headings, placeholders.
5. Citations: the keys cited in main.tex are a subset of the outline's main-text keys and of paper/refs.bib; the only outline key
   that may be missing from main.tex is clopper1934use (cited only for the collapse rate, which the main text no longer reports).
Exit 1 if a check other than the number listing fails; new or missing numbers are printed for reading by hand.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTLINE = ROOT / "paper/outline_clean.tex"
MAIN = ROOT / "paper/manuscript/main.tex"
SUPP = ROOT / "paper/manuscript/supplement.tex"
S10 = ROOT / "paper/supp/tableS10.tex"

NUM = re.compile(r"(?<![A-Za-z0-9.])([+-]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?")
DECLARATIONS = ["Ethics approval and consent to participate", "Consent for publication",
                "Availability of data and materials", "Competing interests", "Funding", "Authors' contributions",
                "Acknowledgements", "Authors' information"]
MAY_DROP = {"clopper1934use"}  # outline keys that main.tex need not cite
PLACEHOLDERS = ["[Funding statement to be added by the authors]", "[Authors' contributions to be added by the authors]",
                "[Acknowledgements to be added by the authors]", "[release tag and DOI to be added]"]
FORBIDDEN = [
    (r"\b(?=[0-9a-f]*[0-9])(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b", "commit hash"),
    (r"(?i)commit", "commit"),
    (r"(?i)branch(?!es that use labels)", "branch"),
    (r"Pass ", "Pass "),
    (r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}", "month and year"),
    (r"(?i)pre-?regist", "pre-regist"),
    (r"(?i)registered", "registered"),
    (r"\\tbd\b", "\\tbd"),
    (r"\\res\b", "\\res"),
    (r"\\pp\{", "\\pp{"),
    (r"Res-", "Res-"),
    (r"Disc-", "Disc-"),
    (r"Writer's outline", "Writer's outline"),
    (r"(?<![\w.])[\w.-]+/[\w./-]+\.(py|tex|csv|json|md|png|pdf|txt)\b", "file path"),
    (r"\bpaper/", "file path"),
]


def strip_comments(tex):
    return re.sub(r"(?m)(?<!\\)%.*$", "", tex)


def printed(tex):
    """TeX source reduced to the text whose numbers are printed: no comments, citation keys, labels or file names."""
    t = strip_comments(tex)
    t = re.sub(r"\\(cite[a-z]*|label|ref|input|bibliography|includegraphics)(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\(begin|end)\{[a-z*]+\}(\[[^\]]*\])?", " ", t)
    t = re.sub(r"\\hd\{[^}]*\}\{[^}]*\}", "\n\n", t)  # outline headings and their word budgets
    t = re.sub(r"\\pp\{[^{}]*\}", "\n\n", t)  # outline paragraph labels (first argument only)
    return t.replace("---", " - ").replace("--", " - ")


def paragraphs(text):
    out = []
    for block in re.split(r"\n\s*\n", text):
        nums = ["".join(m.groups(default="")) for m in NUM.finditer(block)]
        if nums:
            words = " ".join(re.sub(r"\\[a-zA-Z]+|[{}$]", " ", block).split())
            out.append((words[:70], nums))
    return out


def outline_main_text():
    tex = OUTLINE.read_text()
    start, end = tex.index(r"\hd{Abstract}"), tex.index(r"\hd{Supplementary material}")
    return tex[start:end]


def manuscript_text():
    tex = MAIN.read_text()
    return tex[tex.index(r"\abstract{"):tex.index(r"\end{document}")]


def check_numbers():
    before = paragraphs(printed(outline_main_text()))
    after = paragraphs(printed(manuscript_text()))
    for name, paras in (("outline_clean.tex (main text)", before), ("main.tex", after)):
        print(f"== numbers per paragraph: {name}")
        for i, (head, nums) in enumerate(paras, 1):
            print(f"  [{i}] {head}: {' '.join(nums)}")
    vb = {n for _, nums in before for n in nums}
    va = {n for _, nums in after for n in nums}
    print(f"== distinct values: outline {len(vb)}, main.tex {len(va)}")
    for label, diff, paras in (("new in main.tex", va - vb, after), ("missing from main.tex", vb - va, before)):
        print(f"== {label}: {sorted(diff) or 'none'}")
        for v in sorted(diff):
            where = [head for head, nums in paras if v in nums]
            print(f"  {v}: {' | '.join(where)}")


S10_MAY_DIFFER = (r"\caption{Direct biology check (", "Scanorama & -- & ")  # starts of the two lines Pass 35 changed


def check_table_s10(fails):
    """Until Pass 35 the table file had to equal the outline's float. The outline is frozen, and Pass 35 (2026-11-12) changed two
    lines of the table: the caption lost the word that rule SI-122 forbids, and the Scanorama row was re-read after the Scanorama
    fit with 80 neighbours on ATAC large was added. So this checks what still holds: the same number of lines, every line equal to
    the outline's except those two, and those two still the caption and the Scanorama row (same start)."""
    tex = OUTLINE.read_text()
    i = tex.index(r"\label{tab:s10}")
    float_src = tex[tex.rindex(r"\begin{table}[t]", 0, i):tex.index(r"\end{table}", i) + len(r"\end{table}")]
    old, new = float_src.strip().split("\n"), S10.read_text().strip().split("\n")
    if len(old) != len(new) or any(a != b and not any(a.startswith(p) and b.startswith(p) for p in S10_MAY_DIFFER)
                                   for a, b in zip(old, new)):
        fails.append("paper/supp/tableS10.tex differs from the Table S10 float of outline_clean.tex outside its caption and "
                     "Scanorama row")


def check_forbidden(fails):
    for path in (MAIN, SUPP):
        # the image and \input arguments are the bundle paths the build needs, not file paths printed for readers
        tex = re.sub(r"\\(includegraphics|input)(\[[^\]]*\])?\{[^}]*\}", lambda m: " " * len(m.group(0)), path.read_text())
        for pat, what in FORBIDDEN:
            for m in re.finditer(pat, tex):
                line = tex.count("\n", 0, m.start()) + 1
                fails.append(f"{path.name}:{line}: forbidden {what}: {m.group(0)!r}")


def check_structure(fails):
    tex = MAIN.read_text()
    src = strip_comments(tex)
    body = src[src.index(r"\section{Background}"):src.index(r"\bibliography{refs}")]
    first = []
    for m in re.finditer(r"(?<!Supplementary )(Figure|Table)~?\s*(\d)", body):
        item = f"{m.group(1)} {m.group(2)}"
        if item not in first:
            first.append(item)
    if first != ["Figure 1", "Figure 2", "Figure 3", "Figure 4", "Figure 5", "Figure 6", "Figure 7"]:   # Pass 37: Figure 5 downstream biology; Pass 39: 6 selection scores, 7 placement
        fails.append(f"first mentions of main figures and tables in the body: {first}")
    for pat in (r"\\begin\{(itemize|enumerate)\}", r"\\(clearpage|newpage|pagebreak)\b"):
        if re.search(pat, src):
            fails.append(f"main.tex contains {pat}")
    abstract = src[src.index(r"\abstract{"):src.index(r"\keywords{")]
    if re.search(r"\\cite", abstract):
        fails.append("the abstract contains a citation")
    kw = re.search(r"\\keywords\{([^}]*)\}", src).group(1).split(",")
    if not 3 <= len(kw) <= 10:
        fails.append(f"{len(kw)} keywords")
    for h in DECLARATIONS:
        if f"\\subsection*{{{h}}}" not in src:
            fails.append(f"Declarations heading missing: {h}")
    for p in PLACEHOLDERS:
        if p not in src:
            fails.append(f"placeholder missing: {p}")
    if "Additional file 1" not in body:
        fails.append("Additional file 1 is not named in the body text")
    print(f"== first mentions: {', '.join(first)}; keywords: {len(kw)}; placeholders: {len(PLACEHOLDERS)} present")
    caps = re.findall(r"\\caption\{(.*)\}\n\\label", src)
    text = src[src.index(r"\section{Background}"):src.index(r"\section*{List of abbreviations}")]
    print(f"== words (white-space split, commands removed): main text Background to Conclusions {words(text)}, "
          f"main-figure legends {sum(words(c) for c in caps)}")


def words(tex):
    t = re.sub(r"\\(cite[a-z]*|label|ref)\{[^}]*\}", " ", tex)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t.replace("---", "-").replace("--", "-"))
    return len(re.sub(r"[{}]", "", t).split())


def cite_keys(tex):
    return {k.strip() for g in re.findall(r"\\cite[a-z]*\{([^}]*)\}", strip_comments(tex)) for k in g.split(",")}


def check_citations(fails):
    before, after = cite_keys(outline_main_text()), cite_keys(MAIN.read_text())
    bib = set(re.findall(r"@\w+\{([^,\s]+),", (ROOT / "paper/refs.bib").read_text()))
    dropped, added = before - after - MAY_DROP, after - before
    if dropped or added:
        fails.append(f"cited set changed: dropped {sorted(dropped)}, added {sorted(added)}")
    if after - bib:
        fails.append(f"keys not in refs.bib: {sorted(after - bib)}")
    print(f"== citations: {len(after)} keys cited in main.tex, {len(before)} in the outline's main text")


def main():
    fails = []
    check_numbers()
    check_citations(fails)
    check_table_s10(fails)
    check_forbidden(fails)
    check_structure(fails)
    for f in fails:
        print("FAIL", f)
    print("conversion checks:", "FAIL" if fails else "OK", f"({len(fails)} problems)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
