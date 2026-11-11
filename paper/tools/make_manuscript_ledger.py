"""Write paper/manuscript_numbers.csv, the number ledger of the journal manuscript paper/manuscript/main.tex.

Usage, from the repository root:  python paper/tools/make_manuscript_ledger.py
For every row of the earlier ledgers whose location is in paper/outline.tex (or its abstract) and that no later ledger has
superseded, one row is written that names it in `supersedes` and copies `written`, `source`, `selector` and `fmt` unchanged, so
the value is still re-read from its data by check_ledger.py. The row gets a location in main.tex in two cases. (1) Its old
anchor has three or more words, holds the value as a whole token and is printed word for word exactly once in main.tex: the
anchor is kept. (2) The value is distinctive (it has a digit and is a decimal, a list, or three or more characters long), is
printed as a whole token (not inside another number or word), and one occurrence is the only one or shares more words with
the old anchor and note than every other occurrence: a new anchor is the shortest run of words around it that is printed once.
Otherwise the location is empty. Rows that stood at different places of the outline never share one printed spot: the row
whose old anchor fits the spot best keeps it (rows that checked the same place of the outline from different sources may share
it). Rows that an expr= selector of a new row refers to are copied unchanged, without location, because check_ledger.py
evaluates expr= within one ledger."""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abstract_words as aw  # noqa: E402
import check_ledger as cl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OLD, NEW, OUT = "paper/outline.tex", "paper/manuscript/main.tex", "paper/manuscript_numbers.csv"
FIELDS = ["id", "location", "written", "source", "selector", "fmt", "note", "supersedes"]
STOP = set("the a an of and in to at on by for with is are was were its it or as from that this be than each per not no all one "
           "two three four five six seven eight nine ten their them they which when where while".split())


def printed(tex):
    return re.sub(r"(?m)(?<!\\)%.*$", "", tex)


def words(s):
    s = re.sub(r"\\[A-Za-z]+", " ", s)
    return {t for t in re.findall(r"[a-z][a-z\-]{2,}", s.lower()) if t not in STOP}


def occurrences(text, w):
    """Start of every place where w is printed as a whole token (not inside another number or word)."""
    return [m.start() for m in re.finditer(rf"(?<![\w.,\-]){re.escape(w)}(?![\w]|[.,]\d)", text)]


def distinctive(w):
    return bool(re.search(r"\d", w)) and (len(w) >= 3 or "." in w or "," in w or " " in w)


def unique_anchor(text, i, w):
    """Shortest run of whole words around position i, inside its own line, that contains w and occurs once in text."""
    ls = text.rfind("\n", 0, i) + 1
    le = text.find("\n", i)
    le = len(text) if le < 0 else le
    lo, hi = i, i + len(w)
    while True:
        piece = text[lo:hi]
        if text.count(piece) == 1 and len(piece.split()) >= 3:
            return piece
        nl = text.rfind(" ", ls, max(lo - 1, ls))
        nh = text.find(" ", hi + 1, le)
        new_lo, new_hi = (nl + 1 if nl >= ls else ls), (nh if nh >= 0 else le)
        if (new_lo, new_hi) == (lo, hi):
            return piece if text.count(piece) == 1 and piece.strip() else None
        lo, hi = new_lo, new_hi


def read_ledgers(root, ledgers):
    """(rows in ledger order, ids that a ledger supersedes, first row by id) for the ledgers that have a location column."""
    rows, superseded, by_id = [], set(), {}
    for led in ledgers:
        for r in csv.DictReader(open(Path(root) / led, newline="")):
            if "location" not in r or not r.get("id"):
                continue
            rows.append(r)
            by_id.setdefault(r["id"], r)
            if r.get("supersedes"):
                superseded.add(r["supersedes"])
    return rows, superseded, by_id


def build(root, ledgers):
    rows, superseded, by_id = read_ledgers(root, ledgers)
    tex, old_tex = (Path(root) / NEW).read_text(), (Path(root) / OLD).read_text()
    texts = {OLD: printed(tex), "abstract:" + OLD: aw.active_text(aw.abstract(tex), [])}
    prefix = {OLD: NEW, "abstract:" + OLD: "abstract:" + NEW}
    out, stats = [], {"re-anchored": 0, "not printed as a whole token or not distinctive": 0, "printed more than once, no clear match": 0,
                      "spot kept by another meaning": 0}
    for r in rows:
        f, _, anchor = (r.get("location") or "").partition("::")
        if f not in texts or r["id"] in superseded:
            continue
        new = {"id": f"MS-{len(out) + 1:04d}", "location": "", "written": r["written"], "source": r["source"],
               "selector": r["selector"], "fmt": r["fmt"], "supersedes": r["id"], "_old": anchor, "_ctx": set(),
               "_spot": (f, old_tex.find(anchor) + anchor.find(r["written"])) if anchor in old_tex else (f, anchor)}
        text, want = texts[f], words(anchor) | words(r.get("note", ""))
        occ = occurrences(text, r["written"]) if distinctive(r["written"]) else []
        scored = sorted(((len(words(text[max(0, i - 120):i + len(r["written"]) + 120]) & want), i) for i in occ), reverse=True)
        clear = len(scored) == 1 or (len(scored) > 1 and scored[0][0] >= 1 and scored[0][0] > scored[1][0])
        if len(anchor.split()) >= 3 and text.count(anchor) == 1 and occurrences(anchor, r["written"]):
            a, at = anchor, text.find(anchor)                    # (1) the old anchor is printed word for word, once
        else:
            a, at = (unique_anchor(text, scored[0][1], r["written"]), scored[0][1]) if clear else (None, 0)   # (2)
        if a:
            new["location"] = f"{prefix[f]}::{a}"
            new["_ctx"] = words(text[max(0, at - 120):at + 120])
            reason = "re-anchored"
        else:
            reason = "printed more than once, no clear match" if occ else "not printed as a whole token or not distinctive"
        new["note"] = "re-anchored in the journal manuscript" if a else f"no location in the journal manuscript ({reason}); value still re-read"
        stats[reason] += 1
        out.append(new)
    spots = {}
    for n in out:
        if n["location"]:
            spots.setdefault((n["location"], n["written"]), []).append(n)
    for group in spots.values():
        if len({n["_spot"] for n in group}) > 1:
            keep = max(group, key=lambda n: len(words(n["_old"]) & n["_ctx"]))
            for n in group:
                if n["_spot"] != keep["_spot"]:
                    n["location"] = ""
                    n["note"] = "no location in the journal manuscript (spot kept by another meaning); value still re-read"
                    stats["re-anchored"] -= 1
                    stats["spot kept by another meaning"] += 1
    need = {m for n in out if "expr=" in n["selector"] for m in re.findall(r"\b[A-Za-z]\w*\b", n["selector"].split("expr=", 1)[1])
            if m in by_id}
    deps, done = [], set()
    while need - done:
        rid = sorted(need - done)[0]
        done.add(rid)
        r = by_id[rid]
        deps.append({"id": rid, "location": "", "written": r["written"], "source": r["source"], "selector": r["selector"],
                     "fmt": r["fmt"], "note": "dependency of an expr= row below, copied unchanged without location", "supersedes": ""})
        need |= {m for m in re.findall(r"\b[A-Za-z]\w*\b", r["selector"].partition("expr=")[2]) if m in by_id}
    order = {r["id"]: k for k, r in reversed(list(enumerate(rows)))}
    deps.sort(key=lambda d: order[d["id"]])
    return deps + out, stats


def main(argv=None, root=ROOT, ledgers=None):
    rows, stats = build(root, ledgers or [led for led in cl.LEDGERS if led != OUT])
    with open(Path(root) / OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\r\n")
        w.writeheader()
        w.writerows(rows)
    n_dep = sum(1 for r in rows if not r["supersedes"])
    print(f"{OUT}: {len(rows) - n_dep} superseding rows ({', '.join(f'{v} {k}' for k, v in stats.items())}); {n_dep} dependency copies")
    return 0


if __name__ == "__main__":  # pragma: no cover  # command-line entry; main() is tested
    sys.exit(main())
