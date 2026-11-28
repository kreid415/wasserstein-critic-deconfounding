#!/usr/bin/env python
"""Flag degenerate latents: a fit whose latent matrix z has fewer than 1% distinct rows (exact equality) is degenerate.
Usage: python latent_check.py --fits FILE.tsv --latents DIR [DIR ...] --out FILE.csv
FILE.tsv has a `tag` column; the latent of a tag is key `z` of the first DIR/<tag>.npz found.
Output columns: tag, n_cells, n_distinct, degenerate.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", required=True)
    ap.add_argument("--latents", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = []
    for tag in pd.read_csv(a.fits, sep="\t", dtype=str, comment="#", keep_default_na=False).tag:
        path = next((p for p in (os.path.join(d, tag + ".npz") for d in a.latents) if os.path.exists(p)), None)
        if path is None:
            sys.exit(f"error: no latent file for tag {tag} in {a.latents}")
        with np.load(path) as f:
            if "z" not in f:
                sys.exit(f"error: tag {tag}: {path} has no key z")
            z = f["z"]
        n_distinct = len(np.unique(z, axis=0))
        rows.append(dict(tag=tag, n_cells=len(z), n_distinct=n_distinct, degenerate=bool(n_distinct < 0.01 * len(z))))
    pd.DataFrame(rows).to_csv(a.out, index=False, lineterminator="\n")


if __name__ == "__main__":  # pragma: no cover  # command-line entry
    main()
