"""Shared fixture (Pass 35, 2026-11-12): paper/figure_data as it was before the Scanorama fit with 80 neighbours on ATAC large was
added, for the tests of earlier passes whose scripts read that folder and whose committed outputs were made from it."""
import shutil
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "figure_data"


@pytest.fixture(scope="session")
def figure_data_before_l80(tmp_path_factory):
    """A temporary copy of paper/figure_data with the kept files of before_scanorama_l80/ in place of the current ones."""
    out = tmp_path_factory.mktemp("before_l80") / "figure_data"
    shutil.copytree(DATA, out, ignore=shutil.ignore_patterns("before_scanorama_l80"))
    shutil.copytree(DATA / "before_scanorama_l80", out, dirs_exist_ok=True)
    return out
