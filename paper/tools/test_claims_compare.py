import json
from pathlib import Path

import pytest

import claims_compare as cc

PAPER = Path(__file__).resolve().parents[1]


def test_original_run_reproduces_the_numbers_main_tex_states(tmp_path):  # test-reason: known-answer check of the claim reader against the figure data of the original run (git history), where main.tex is right
    import subprocess
    import shutil
    d = tmp_path / "orig"
    d.mkdir()
    root = PAPER.parent
    for f in ("fig_scores_points.csv", "fig4_points.csv", "fig5_strong_points.csv", "fig5_reach_check.csv", "tuned_gain_seed_noise.csv",
              "tuned_pairwise_penalty_gaps.csv", "rescaled_score_check_summary.csv"):
        blob = subprocess.run(["git", "show", f"d202ca2:paper/figure_data/{f}"], cwd=root, capture_output=True)
        if blob.returncode:
            pytest.skip("commit d202ca2 (the redraft before the refit) is not in this clone")
        (d / f).write_bytes(blob.stdout)
    q = cc.quantities(d)
    assert q[(196, "penalty cases above conditioned scVI (of 36)")] == 33 and q[(196, "median gain")] == 0.015
    assert q[(196, "gains more than 2 SE above zero")] == 20 and q[(200, "penalty pairs within 2 SE (of 90)")] == 75
    assert q[(212, "penalty cases with higher batch score (of 36)")] == 36 and q[(212, "median batch change")] == 0.03
    assert q[(216, "unconditioned penalty cases above conditioned scVI (of 36)")] == 7
    assert q[(228, "median highest batch gain: pooled")] == 0.094 and q[(228, "median biology change at the shared level: discriminator")] == -0.146
    assert q[(250, "penalty cases above conditioned scVI, min-max scaled (of 36)")] == 20 and q[(192, "most tasks above conditioned scVI for any tool (of 6)")] == 3
    df = cc.main(dict(orig=d, a=d, b=d), tmp_path / "out")
    assert not df.changed_a.any() and len(df) == len(q)
