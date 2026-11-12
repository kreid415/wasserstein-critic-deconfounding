import json

import pandas as pd

from res3_curve_numbers import DATA, numbers


def test_committed_numbers_match_the_tables():
    got = numbers(pd.read_csv(DATA / "curves.csv"), pd.read_csv(DATA / "ranking_pairs.csv"))
    assert got == json.loads((DATA / "res3_curve_numbers.json").read_text())
    assert got["n_pairs_barycenter_lowest"] <= got["n_real_pairs"] and got["n_ranked_pairs"] <= got["n_real_pairs"]
    assert got["n_bstar_within_002_of_plain"] <= got["n_bstar_readings"] == got["n_penalties"] * got["n_ranked_pairs"]  # one reading per penalty and ranked pair
    assert got["atac_small_cond1_loss_min"] <= got["atac_small_cond1_loss_max"] and got["atac_small_cond1_n_below_plain"] <= got["n_penalties"]
    assert got["n_differences_004_or_more_atac_small"] <= got["n_differences_004_or_more"]
