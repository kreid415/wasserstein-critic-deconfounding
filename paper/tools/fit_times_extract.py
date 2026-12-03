#!/usr/bin/env python
"""Wall-clock fit time of every embedding the sweep analysis reads, from the fit record stored in each latent file
(config['fit_seconds'], config['gpu']). Usage: python fit_times_extract.py <latents.tsv> <manifest.tsv> <out.csv>"""
import csv, json, sys
import numpy as np

lat_tsv, man_tsv, out = sys.argv[1:4]
paths = dict(ln.rstrip("\n").split("\t") for ln in open(lat_tsv) if ln.strip())
rows = [ln for ln in open(man_tsv) if ln.strip() and not ln.startswith("#")]
hdr = rows[0].rstrip("\n").split("\t")
man = {r["tag"]: r for r in (dict(zip(hdr, ln.rstrip("\n").split("\t"))) for ln in rows[1:])}
fields = ["tag", "experiment", "task", "arm", "lam", "n_latent", "cond", "seed", "fit_seconds", "gpu", "git_sha", "n_cells", "latent"]
n_missing = 0
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for tag in sorted(paths):
        z = np.load(paths[tag], allow_pickle=True)
        cfg = json.loads(str(z["config"].item() if z["config"].shape == () else z["config"])) if "config" in z.files else {}
        m = man[tag]
        fs = cfg.get("fit_seconds")
        n_missing += fs is None
        w.writerow(dict(tag=tag, experiment=m["experiment"], task=m["task"], arm=m["arm"], lam=m["lam"], n_latent=m.get("n_latent", ""),
                        cond=m["cond"], seed=m["seed"], fit_seconds="" if fs is None else fs, gpu=cfg.get("gpu", ""),
                        git_sha=cfg.get("git_sha", ""), n_cells=cfg.get("n_cells", ""), latent=paths[tag]))
print(f"{len(paths)} latents, {n_missing} without fit_seconds -> {out}")
