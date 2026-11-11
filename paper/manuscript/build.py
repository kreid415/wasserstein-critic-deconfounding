"""Build the BMC manuscript (main.tex) and Additional file 1 (supplement.tex) from a self-contained source bundle.

Usage, from the repository root:  python paper/manuscript/build.py [--no-zip]
Standard library only. Needs `tectonic`, `pdfinfo` and `pdfimages` (on PATH, or in the folders listed in TOOL_DIRS, or via the
environment variables TECTONIC, PDFINFO, PDFIMAGES).

Steps (the run ends with exit 1 and prints every problem if any step fails):
1. Assemble paper/manuscript/build/bundle/ (git-ignored) with byte-identical copies of: main.tex, supplement.tex, sn-jnl.cls and
   sn-vancouver-num.bst from paper/manuscript/; refs.bib and table1.tex from paper/; paper/supp/*.tex as supp/; and every image
   that an uncommented \\includegraphics names, as figures/<name>. A named image that does not exist is a failure.
2. Source checks: supplement.tex and the supp files contain no \\cite; every \\input target exists in the bundle.
3. Build both documents in the bundle with tectonic (logs kept). Failures: non-zero exit; undefined or multiply defined
   references or citations; missing files or characters; overfull boxes wider than 1 pt; BibTeX errors; fewer or more embedded
   images than \\includegraphics commands. BibTeX warnings and other tectonic warnings are printed, not failed.
4. Write paper/manuscript/build/wcd_bmc_manuscript_sources.zip (the bundle's source files, fixed order and timestamps) and
   paper/manuscript/build/build_receipt.json (sha256 of every bundled file, pages, images, warnings). The PDFs stay in the bundle.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
MAN = PAPER / "manuscript"
OUT = MAN / "build"
BUNDLE = OUT / "bundle"
DOCS = ("main", "supplement")
TOOL_DIRS = ["/home/kendall/.claude-science/conda/envs/latex/bin", "/usr/bin"]
OVERFULL_PT = 1.0


def tool(name):
    env = os.environ.get(name.upper())
    if env:
        return env
    found = shutil.which(name)
    if found:
        return found
    for d in TOOL_DIRS:
        if (Path(d) / name).is_file():
            return str(Path(d) / name)
    raise SystemExit(f"build.py: required program not found: {name} (set {name.upper()}=/path/to/{name})")


def strip_comments(tex):
    return re.sub(r"(?m)(?<!\\)%.*$", "", tex)


def includes(tex):
    return re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", strip_comments(tex))


def inputs(tex):
    return re.findall(r"\\input\{([^}]*)\}", strip_comments(tex))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_source(p):
    return p.is_file() and (p.suffix in (".tex", ".bib", ".cls", ".bst") or p.parent.name == "figures")


def assemble(problems):
    """Copy the sources into an empty bundle folder; return {doc: number of \\includegraphics it will typeset}."""
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    (BUNDLE / "supp").mkdir(parents=True)
    (BUNDLE / "figures").mkdir()
    for name in ("main.tex", "supplement.tex", "sn-jnl.cls", "sn-vancouver-num.bst"):
        if not (MAN / name).is_file():
            problems.append(f"missing source file paper/manuscript/{name}")
            continue
        shutil.copyfile(MAN / name, BUNDLE / name)
    for name in ("refs.bib", "table1.tex"):
        shutil.copyfile(PAPER / name, BUNDLE / name)
    for f in sorted((PAPER / "supp").glob("*.tex")):
        shutil.copyfile(f, BUNDLE / "supp" / f.name)
    n_images = {}
    for doc in DOCS:
        top = BUNDLE / f"{doc}.tex"
        if not top.is_file():
            continue
        seen, todo, imgs = set(), [top], []
        while todo:  # follow \input, so that images named in supp files are counted for the document that prints them
            f = todo.pop()
            if f in seen:
                continue
            seen.add(f)
            tex = f.read_text()
            imgs += includes(tex)
            for t in inputs(tex):
                p = BUNDLE / (t if t.endswith(".tex") else t + ".tex")
                if p.is_file():
                    todo.append(p)
                else:
                    problems.append(f"{doc}.tex: \\input{{{t}}} is not in the bundle (expected {p.relative_to(BUNDLE)})")
            if doc == "supplement" and re.search(r"\\cite[a-zA-Z]*\*?(\[[^\]]*\])*\{", strip_comments(tex)):
                problems.append(f"supplement: {f.relative_to(BUNDLE)} contains a citation; Additional file 1 must cite nothing")
        for img in imgs:
            if not re.fullmatch(r"figures/[\w.\-]+\.(png|pdf|jpg)", img):
                problems.append(f"{doc}.tex: image path {img!r} is not figures/<name>.<png|pdf|jpg>")
                continue
            src = PAPER / img
            if not src.is_file():
                problems.append(f"{doc}.tex: image {img} does not exist in paper/figures")
                continue
            shutil.copyfile(src, BUNDLE / img)
        n_images[doc] = len(imgs)
    return n_images


def parse_log(doc, log, problems, notes):
    text = log.read_text(errors="replace")
    joined = text.replace("\n", "")  # TeX wraps log lines at 79 characters
    for pat, what in [
        (r"LaTeX Warning: Reference `[^']*' on page \d+ undefined", "undefined reference"),
        (r"LaTeX Warning: Citation `[^']*'[^.]{0,60}undefined", "undefined citation"),
        (r"Package natbib Warning: Citation `[^']*'[^.]{0,60}undefined", "undefined citation"),
        (r"LaTeX Warning: Label `[^']*' multiply defined", "multiply defined label"),
        (r"LaTeX Warning: There were undefined references", "undefined references"),
        (r"LaTeX Warning: File `[^']*' not found", "missing file"),
        (r"! LaTeX Error: File `[^']*' not found", "missing file"),
        (r"Missing character: There is no [^!]{0,40}!", "missing character"),
        (r"LaTeX Warning: Float too large for page by [\d.]+pt", "float too large"),
        (r"LaTeX Warning: Label\(s\) may have changed", "labels changed; rerun needed"),
    ]:
        for m in sorted(set(re.findall(pat, joined))):
            problems.append(f"{doc}: {what}: {m[:140]}")
    for m in re.finditer(r"Overfull \\([hv])box \(([\d.]+)pt too (wide|high)\)([^\n]*)", text):
        if float(m.group(2)) > OVERFULL_PT:
            problems.append(f"{doc}: overfull \\{m.group(1)}box {m.group(2)}pt {m.group(4).strip()[:80]}")
    n_under = len(re.findall(r"Underfull \\[hv]box", text))
    if n_under:
        notes.append(f"{doc}: {n_under} underfull boxes (not a failure)")


def build(doc, n_expected, problems, notes):
    tectonic = tool("tectonic")
    r = subprocess.run([tectonic, "--keep-logs", "--keep-intermediates", f"{doc}.tex"], cwd=BUNDLE, capture_output=True, text=True)
    out = r.stdout + r.stderr
    pdf = BUNDLE / f"{doc}.pdf"
    if r.returncode or not pdf.is_file():
        errs = [ln for ln in out.splitlines() if ln.startswith("error")]
        problems.append(f"{doc}: tectonic failed (exit {r.returncode}): " + " | ".join(errs[:6]))
        return None
    for ln in out.splitlines():
        if ln.startswith("warning:") and "warnings were issued by the TeX engine" not in ln and "Underfull" not in ln:
            notes.append(f"{doc}: tectonic {ln}")
    parse_log(doc, BUNDLE / f"{doc}.log", problems, notes)
    blg = BUNDLE / f"{doc}.blg"
    if blg.is_file():
        for ln in blg.read_text(errors="replace").splitlines():
            if re.match(r"(I couldn't|I found no|---line \d+ of file|Repeated entry)", ln) or "error message" in ln:
                problems.append(f"{doc}: BibTeX: {ln[:140]}")
            elif ln.startswith("Warning--"):
                notes.append(f"{doc}: BibTeX {ln[:140]}")
    info = subprocess.run([tool("pdfinfo"), str(pdf)], capture_output=True, text=True).stdout
    pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    listing = subprocess.run([tool("pdfimages"), "-list", str(pdf)], capture_output=True, text=True).stdout
    n_img = sum(1 for ln in listing.splitlines()[2:] if len(ln.split()) > 2 and ln.split()[2] == "image")
    if n_img != n_expected:
        problems.append(f"{doc}: {n_img} images embedded in the PDF but {n_expected} \\includegraphics commands")
    return {"pages": pages, "images_embedded": n_img, "images_expected": n_expected, "pdf_sha256": sha256(pdf)}


def write_zip():
    files = sorted(p for p in BUNDLE.rglob("*") if is_source(p))
    z = OUT / "wcd_bmc_manuscript_sources.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zi = zipfile.ZipInfo(str(p.relative_to(BUNDLE)), date_time=(2020, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, p.read_bytes())
    return z, files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-zip", action="store_true", help="build and check only; do not write the sources zip")
    a = ap.parse_args(argv)
    problems, notes, receipt = [], [], {"documents": {}}
    n_images = assemble(problems)
    for doc in DOCS:
        if doc in n_images:
            got = build(doc, n_images[doc], problems, notes)
            if got:
                receipt["documents"][doc] = got
                print(f"{doc}.pdf: {got['pages']} pages, {got['images_embedded']} of {got['images_expected']} images embedded")
    for n in notes:
        print("note:", n)
    for p in problems:
        print("FAIL", p)
    if not problems and not a.no_zip:
        z, files = write_zip()
        receipt["zip"] = {"path": str(z.relative_to(ROOT)), "sha256": sha256(z), "files": len(files)}
        print(f"zip: {z.relative_to(ROOT)} ({len(files)} files)")
    receipt["sources"] = {str(p.relative_to(BUNDLE)): sha256(p) for p in sorted(BUNDLE.rglob("*")) if is_source(p)}
    receipt["notes"], receipt["problems"] = notes, problems
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "build_receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print("build:", "FAIL" if problems else "OK", f"({len(problems)} problems, {len(notes)} notes)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
