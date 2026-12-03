#!/usr/bin/env python3
"""Exit 0 only if job_summary.json (copied to the workdir by the R3 job) shows all 50 R3 tags final and the runner gate passed."""
import json, sys
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "job_summary.json"))
g = d.get("gate", {})
ok = (d.get("mode") == "run" and d.get("runner_exit") == 0 and g.get("ok") is True and g.get("n_final") == 50
      and g.get("n_rows") == 50 and not g.get("missing") and not d.get("problems")
      and d.get("tags_sha256") == "72fced359675755acb7733b686921eeaa182aaddede15452deb54a4c1ce2d511")
print(json.dumps({"slurm_job_id": d.get("slurm_job_id"), "counts": d.get("counts"), "n_final": g.get("n_final"), "ok": ok}))
sys.exit(0 if ok else 1)
