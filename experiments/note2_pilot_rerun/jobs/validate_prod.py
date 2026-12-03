#!/usr/bin/env python3
"""Exit 0 only if job_summary.json shows N of N tags final, runner exit 0, gate ok, and the expected tag-list hash. Usage: validate_prod.py SUMMARY N TAGS_SHA256"""
import json, sys
d = json.load(open(sys.argv[1])); n = int(sys.argv[2]); g = d.get("gate", {})
ok = (d.get("mode") == "run" and d.get("runner_exit") == 0 and g.get("ok") is True and g.get("n_final") == n and g.get("n_rows") == n
      and not g.get("missing") and not d.get("problems") and d.get("tags_sha256") == sys.argv[3])
print(json.dumps({"slurm_job_id": d.get("slurm_job_id"), "counts": d.get("counts"), "n_final": g.get("n_final"), "ok": ok}))
sys.exit(0 if ok else 1)
