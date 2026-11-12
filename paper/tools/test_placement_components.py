import json

import pandas as pd
import pytest

from placement_components import DATA, main, numbers


def test_committed_numbers_match_the_tables_and_a_bad_difference_column_stops_the_script(tmp_path):
    out = tmp_path / "placement_components.json"
    main(out)  # the script's own output file, rewritten here to a temporary path
    got = json.loads(out.read_text())
    assert got == json.loads((DATA / "placement_components.json").read_text())
    assert got["n_batch_higher"] + got["n_batch_not_higher"] == got["n_combinations"]
    assert got["n_both_higher"] <= min(got["n_batch_higher"], got["n_bio_higher"])
    ts, cv = pd.read_csv(DATA / "transfer_strength.csv"), pd.read_csv(DATA / "curves.csv")
    with pytest.raises(AssertionError):
        numbers(ts.assign(S_minus_plain_scvi=ts.S_minus_plain_scvi + 1e-6), cv)
