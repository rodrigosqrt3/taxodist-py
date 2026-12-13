"""
Diagnostic output (progress and verbose messages, "Error: ..." notices) goes
to stderr, like R's cli messages; deliberate displays stay on stdout.
"""
from unittest.mock import patch

import pytest

import taxodist
from taxodist import fetch

LINEAGES = {
    "A": ["Biota", "X", "A"],
    "B": ["Biota", "X", "B"],
}


def lineage(taxon, **kwargs):
    return LINEAGES.get(taxon)


@pytest.fixture
def lineages():
    with patch("taxodist.fetch.get_lineage", side_effect=lineage), \
         patch("taxodist.distance.get_lineage", side_effect=lineage), \
         patch("taxodist.utils.get_lineage", side_effect=lineage):
        yield


def only_stderr(capsys, *needles):
    captured = capsys.readouterr()
    assert captured.out == ""
    for needle in needles:
        assert needle in captured.err


def test_lineage_errors_go_to_stderr(capsys, lineages):
    assert taxodist.taxo_distance("Nothing", "A") is None
    only_stderr(capsys, "Error: Could not retrieve lineage for Nothing")
    assert taxodist.taxo_distance("A", "Nothing") is None
    only_stderr(capsys, "Error: Could not retrieve lineage for Nothing")
    assert taxodist.mrca("A", "Nothing") is None
    only_stderr(capsys, "Error: Could not retrieve lineage for Nothing")
    assert taxodist.compare_lineages("A", "Nothing") is None
    only_stderr(capsys, "Error: Could not retrieve one or both lineages")
    assert taxodist.taxo_path("Nothing", "A") is None
    only_stderr(capsys, "Error: Could not retrieve lineage for Nothing")
    assert taxodist.taxo_path("A", "Nothing") is None
    only_stderr(capsys, "Error: Could not retrieve lineage for Nothing")
    assert taxodist.closest_relative("Nothing", ["A"]) is None
    only_stderr(capsys, "Error: Could not retrieve lineage for Nothing")
    assert taxodist.focal_distances("Nothing", ["A"], progress=False) is None
    only_stderr(capsys, "Error: Could not retrieve lineage for Nothing")


def test_progress_messages_go_to_stderr(capsys, lineages):
    taxodist.distance_matrix(["A", "B"])
    only_stderr(capsys, "Fetching 2 lineages", "Computing distances", "Done.")
    taxodist.focal_distances("A", ["B"])
    only_stderr(capsys, "Computing focal distances", "Done.")


def test_results_stay_on_stdout(capsys, lineages):
    result = taxodist.taxo_distance("A", "B")
    taxodist.print_taxodist_result(result)
    captured = capsys.readouterr()
    assert "Distance" in captured.out and captured.err == ""
    taxodist.compare_lineages("A", "B")
    captured = capsys.readouterr()
    assert "Lineage Comparison" in captured.out and captured.err == ""


def test_cache_messages_go_to_stderr(tmp_path, capsys):
    path = tmp_path / "cache.pkl"
    fetch.clear_cache()
    fetch.save_cache(str(path))
    only_stderr(capsys, "Cache saved")
    fetch.load_cache(str(path))
    only_stderr(capsys, "Cache loaded")
    fetch.cache_info()
    captured = capsys.readouterr()
    assert "taxodist Cache" in captured.out and captured.err == ""
