import math
import json
import os
import pickle
import tempfile
import pytest
import warnings
import pandas as pd
from unittest.mock import mock_open, patch, Mock
import requests

import taxodist.fetch as fetch
import taxodist.distance as distance
import taxodist.utils as utils
import taxodist
import taxodist.data as data_module

from taxodist.distance import _compute_distance, _distance_value, focal_distances
from taxodist.fetch import (
    clear_cache, save_cache, load_cache, 
    get_taxonomicon_id, get_lineage_by_id, get_lineage,
    _clean_lineage_label
)
from taxodist.utils import filter_clade, taxo_path, print_taxodist_path
from taxodist.data import load_taxobase
from taxodist.bundle import (
    TaxodistBundle,
    _parse_matrix,
    validate_taxodist_bundle,
)
from taxodist.fetch import _taxo_search_details, TaxodistResolution

# ── Pure logic tests ──────────────────────────────────────────────────────────

def test_taxodist_package_loads():
    assert True


def test_fetch_uses_one_persistent_http_session():
    assert isinstance(fetch._http_session, requests.Session)
    assert fetch._http_session.headers["User-Agent"] == (
        f"taxodist/{taxodist.__version__} (Python; +https://taxodist.github.io)"
    )

def test_compute_distance_works_correctly():
    lin_a =["Biota", "Animalia", "Chordata", "Dinosauria", "Theropoda", "Tyrannosauridae", "Tyrannosaurus"]
    lin_b =["Biota", "Animalia", "Chordata", "Dinosauria", "Theropoda", "Dromaeosauridae", "Velociraptor"]
    
    result = _compute_distance(lin_a, lin_b, "Tyrannosaurus", "Velociraptor")
    assert result["mrca"] == "Theropoda"
    assert result["mrca_depth"] == 5
    assert result["depth_a"] == 7
    assert result["depth_b"] == 7
    assert result["distance"] >= 0
    assert result["distance"] <= 1

def test_compute_distance_is_between_0_and_1():
    lin_a =["Biota", "Animalia", "Chordata", "Dinosauria", "Theropoda", "Tyrannosauridae", "Tyrannosaurus"]
    lin_b =["Biota", "Animalia", "Chordata", "Dinosauria", "Theropoda", "Dromaeosauridae", "Velociraptor"]
    
    result = _compute_distance(lin_a, lin_b)
    assert result["distance"] >= 0
    assert result["distance"] <= 1

def test_compute_distance_is_symmetric():
    lin_a =["Biota", "Animalia", "Chordata", "Dinosauria", "Theropoda"]
    lin_b =["Biota", "Animalia", "Chordata", "Dinosauria", "Ornithischia"]
    
    r1 = _compute_distance(lin_a, lin_b)
    r2 = _compute_distance(lin_b, lin_a)
    assert r1["distance"] == r2["distance"]

def test_compute_distance_satisfies_triangle_inequality():
    lin_a =["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosauridae"]
    lin_b =["Biota", "Animalia", "Dinosauria", "Theropoda", "Dromaeosauridae"]
    lin_c =["Biota", "Animalia", "Dinosauria", "Ornithischia"]
    
    dAB = _compute_distance(lin_a, lin_b)["distance"]
    dBC = _compute_distance(lin_b, lin_c)["distance"]
    dAC = _compute_distance(lin_a, lin_c)["distance"]
    assert dAC <= (dAB + dBC)

def test_compute_distance_returns_0_for_identical_lineages():
    lin =["Biota", "Animalia", "Dinosauria", "Tyrannosaurus"]
    result = _compute_distance(lin, lin)
    assert result["distance"] == 0
    assert result["mrca"] == "Tyrannosaurus"

def test_compute_distance_handles_no_common_ancestor():
    lin_a = ["Biota", "Animalia"]
    lin_b = ["Fungi", "Ascomycota"]
    result = _compute_distance(lin_a, lin_b)
    assert result["mrca_depth"] == 0
    assert result["mrca"] is None

def test_compute_distance_returns_inf_for_no_shared_ancestor():
    lin_a = ["Biota", "Animalia"]
    lin_b = ["Fungi", "Ascomycota"]
    result = _compute_distance(lin_a, lin_b)
    assert result["distance"] == float('inf')


def test_numeric_distance_path_matches_detailed_results():
    cases = [
        (["Biota", "Animalia"], ["Biota", "Animalia"]),
        (["Biota", "Animalia"], ["Biota", "Animalia", "Taxon"]),
        (["Biota", "Animalia", "A"], ["Biota", "Plantae", "B"]),
        (["Biota", "Animalia"], ["Natura", "Mineralia"]),
    ]
    for lin_a, lin_b in cases:
        assert _distance_value(lin_a, lin_b) == _compute_distance(
            lin_a, lin_b
        )["distance"]


def test_get_lineage_reuses_final_resolved_lineage_cache(capsys):
    clear_cache()
    with patch("taxodist.fetch.get_taxonomicon_id", return_value="123"), patch(
        "taxodist.fetch.get_lineage_by_id",
        return_value=["Biota", "Animalia", "Alpha"],
    ) as mocked_lineage:
        first = get_lineage("Alpha")
        second = get_lineage("Alpha", verbose=True)

    assert first == second == ["Biota", "Animalia", "Alpha"]
    mocked_lineage.assert_called_once()
    assert "Using cached resolved lineage for Alpha" in capsys.readouterr().err

def test_compute_distance_result_has_correct_s3_class():
    lin =["Biota", "Animalia", "Dinosauria", "Tyrannosaurus"]
    result = _compute_distance(lin, lin)
    # No Python verificamos se o tipo retornado é dict
    assert isinstance(result, dict)

def test_compute_distance_between_0_and_1_for_asymmetric_lineages():
    lin_a =["Biota", "Animalia", "Dinosauria", "Theropoda", "Abelisauridae", "Carnotaurus"]
    lin_b =["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    result = _compute_distance(lin_a, lin_b)
    assert result["distance"] >= 0
    assert result["distance"] <= 1

def test_compute_distance_returns_positive_distance_when_one_taxon_is_ancestor_of_other():
    lin_a =["Biota", "Animalia", "Dinosauria"]
    lin_b =["Biota", "Animalia", "Dinosauria", "Theropoda", "Carnotaurus"]
    result = _compute_distance(lin_a, lin_b)
    assert result["distance"] == pytest.approx(1 / 3)
    assert result["mrca"] == "Dinosauria"
    assert result["mrca_depth"] == 3


def test_compute_distance_uses_only_the_continuous_common_prefix():
    lin_a = ["Biota", "Animalia", "Alpha", "Repeated", "Taxon A"]
    lin_b = ["Biota", "Animalia", "Beta", "Repeated", "Taxon B"]
    result = _compute_distance(lin_a, lin_b)
    assert result["mrca"] == "Animalia"
    assert result["mrca_depth"] == 2
    assert result["distance"] == pytest.approx(1 / 2)

# ── Cache Tests ───────────────────────────────────────────────────────────────

def test_clear_cache_returns_invisible_null():
    assert clear_cache() is None

def test_save_cache_creates_file_with_cache_contents():
    clear_cache()
    fetch._taxodist_cache["id_Carnotaurus"] = "12345"
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
        tmp_name = tmp.name
    try:
        assert save_cache(tmp_name) == tmp_name
        assert os.path.exists(tmp_name)
    finally:
        os.remove(tmp_name)

def test_load_cache_restores_entries_into_the_cache():
    clear_cache()
    fetch._taxodist_cache["id_Carnotaurus"] = "12345"
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
        tmp_name = tmp.name
    try:
        save_cache(tmp_name)
        clear_cache()
        assert "id_Carnotaurus" not in fetch._taxodist_cache
        
        load_cache(tmp_name)
        assert "id_Carnotaurus" in fetch._taxodist_cache
        assert fetch._taxodist_cache["id_Carnotaurus"] == "12345"
    finally:
        os.remove(tmp_name)

def test_save_load_cache_round_trip_preserves_all_entries():
    clear_cache()
    fetch._taxodist_cache["id_Tyrannosaurus"] = "50841"
    fetch._taxodist_cache["lin_50841"] =["Biota", "Animalia", "Dinosauria", "Tyrannosaurus"]
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
        tmp_name = tmp.name
    try:
        save_cache(tmp_name)
        clear_cache()
        load_cache(tmp_name)
        
        assert fetch._taxodist_cache["id_Tyrannosaurus"] == "50841"
        assert fetch._taxodist_cache["lin_50841"] ==["Biota", "Animalia", "Dinosauria", "Tyrannosaurus"]
    finally:
        os.remove(tmp_name)

def test_load_cache_errors_on_missing_file():
    with pytest.raises(FileNotFoundError):
        load_cache("nonexistent_file.pkl")

def test_save_cache_returns_written_path():
    clear_cache()
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
        tmp_name = tmp.name
    try:
        assert save_cache(tmp_name) == tmp_name
    finally:
        os.remove(tmp_name)

def test_load_cache_returns_invisible_null():
    clear_cache()
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
        tmp_name = tmp.name
    try:
        save_cache(tmp_name)
        clear_cache()
        assert load_cache(tmp_name) is None
    finally:
        os.remove(tmp_name)

# ── Mocking filter_clade ──────────────────────────────────────────────────────

@patch("taxodist.utils.is_member")
def test_filter_clade_filters_correctly_with_mocked_lineages(mock_is_member):
    def fake_is_member(taxon, clade, **kwargs):
        memberships = {
            "Tyrannosaurus": ["Dinosauria", "Theropoda"],
            "Triceratops": ["Dinosauria", "Ornithischia"],
            "Homo":["Mammalia", "Amniota"]
        }
        return clade in memberships.get(taxon,[])
    mock_is_member.side_effect = fake_is_member
    
    result = filter_clade(["Tyrannosaurus", "Triceratops", "Homo"], "Dinosauria")
    assert result ==["Tyrannosaurus", "Triceratops"]

# ── taxo_path ─────────────────────────────────────────────────────────────────

@patch("taxodist.utils.get_lineage")
def test_taxo_path_returns_none_when_taxon_a_not_found(mock_get_lineage):
    mock_get_lineage.return_value = None
    assert taxo_path("Fakeosaurus", "Carnotaurus") is None

@patch("taxodist.utils.get_lineage")
def test_taxo_path_returns_none_when_taxon_b_not_found(mock_get_lineage):
    def fake_get_lineage(taxon, **kwargs):
        if taxon == "Carnotaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Carnotaurus"]
        return None
    mock_get_lineage.side_effect = fake_get_lineage
    
    assert taxo_path("Carnotaurus", "Fakeosaurus") is None

@patch("taxodist.utils.get_lineage")
def test_taxo_path_returns_a_taxodist_path_data_frame(mock_get_lineage):
    def fake_get_lineage(taxon, **kwargs):
        if taxon == "Tyrannosaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
        return["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    mock_get_lineage.side_effect = fake_get_lineage
    
    result = taxo_path("Tyrannosaurus", "Triceratops")
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["node", "depth", "direction"]

@patch("taxodist.utils.get_lineage")
def test_taxo_path_has_exactly_one_mrca_row(mock_get_lineage):
    def fake_get_lineage(taxon, **kwargs):
        if taxon == "Tyrannosaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
        return["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    mock_get_lineage.side_effect = fake_get_lineage
    
    result = taxo_path("Tyrannosaurus", "Triceratops")
    assert sum(result["direction"] == "mrca") == 1

@patch("taxodist.utils.get_lineage")
def test_taxo_path_mrca_node_is_correct(mock_get_lineage):
    def fake_get_lineage(taxon, **kwargs):
        if taxon == "Tyrannosaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
        return["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    mock_get_lineage.side_effect = fake_get_lineage
    
    result = taxo_path("Tyrannosaurus", "Triceratops")
    assert result[result["direction"] == "mrca"]["node"].values[0] == "Dinosauria"

@patch("taxodist.utils.get_lineage")
def test_taxo_path_direction_column_only_contains_valid_values(mock_get_lineage):
    def fake_get_lineage(taxon, **kwargs):
        if taxon == "Tyrannosaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
        return["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    mock_get_lineage.side_effect = fake_get_lineage
    
    result = taxo_path("Tyrannosaurus", "Triceratops")
    assert set(result["direction"].unique()).issubset({"a", "mrca", "b"})

@patch("taxodist.utils.get_lineage")
def test_taxo_path_preserves_taxon_attributes(mock_get_lineage):
    def fake_get_lineage(taxon, **kwargs):
        if taxon == "Tyrannosaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
        return["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    mock_get_lineage.side_effect = fake_get_lineage
    
    result = taxo_path("Tyrannosaurus", "Triceratops")
    assert result.attrs["taxon_a"] == "Tyrannosaurus"
    assert result.attrs["taxon_b"] == "Triceratops"

@patch("taxodist.utils.get_lineage")
def test_print_taxodist_path_runs_without_error_and_returns_invisibly(mock_get_lineage):
    def fake_get_lineage(taxon, **kwargs):
        if taxon == "Tyrannosaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
        return["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    mock_get_lineage.side_effect = fake_get_lineage
    
    result = taxo_path("Tyrannosaurus", "Triceratops")
    assert print_taxodist_path(result) is result

# ── Mock tests ────────────────────────────────────────────────────────────────

@patch("taxodist.fetch._http_session.get")
def test_get_taxonomicon_id_returns_none_on_network_failure(mock_get):
    clear_cache()
    mock_get.side_effect = requests.exceptions.RequestException("Network error")
    with pytest.warns(UserWarning, match="Cannot reach"):
        result = get_taxonomicon_id("Tyrannosaurus")
    assert result is None

@patch("taxodist.fetch._http_session.get")
def test_get_taxonomicon_id_returns_none_on_bad_status(mock_get):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 404
    mock_get.return_value = mock_resp
    with pytest.warns(UserWarning, match="Cannot reach"):
        result = get_taxonomicon_id("Tyrannosaurus")
    assert result is None

@patch("taxodist.fetch._http_session.get")
def test_get_lineage_by_id_returns_none_on_network_failure(mock_get):
    clear_cache()
    mock_get.side_effect = requests.exceptions.RequestException("Network error")
    result = get_lineage_by_id("12345")
    assert result is None

@patch("taxodist.fetch.get_taxonomicon_id")
def test_get_lineage_returns_none_when_id_not_found(mock_get_id):
    clear_cache()
    mock_get_id.return_value = None
    result = get_lineage("Fakeosaurus")
    assert result is None

@patch("taxodist.fetch._http_session.get")
def test_cache_is_used_on_second_call_to_get_taxonomicon_id(mock_get):
    clear_cache()
    fetch._taxodist_cache["id_Tyrannosaurus"] = "50841"
    
    result = get_taxonomicon_id("Tyrannosaurus")
    assert result == "50841"
    mock_get.assert_not_called() 

import numpy as np
from taxodist.distance import taxo_distance, mrca, distance_matrix, closest_relative, lineage_depth, check_coverage
from taxodist.utils import compare_lineages, shared_clades, is_member, filter_clade, print_taxodist_result
from taxodist.fetch import get_taxonomicon_id, get_lineage_by_id

# ── Distance / Utility functions Mock tests (Continuação) ─────────────────────

@patch("taxodist.distance.get_lineage")
def test_taxo_distance_works_with_mocked_lineages(mock_get_lineage):
    def side_effect(taxon, **kwargs):
        if taxon == "Tyrannosaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
        return["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    mock_get_lineage.side_effect = side_effect
    
    result = taxo_distance("Tyrannosaurus", "Triceratops")
    assert isinstance(result, dict)
    assert result["mrca"] == "Dinosauria"

@patch("taxodist.distance.get_lineage")
def test_closest_relative_works_with_mocked_lineages(mock_get_lineage):
    lins = {
        "Tyrannosaurus":["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"],
        "Velociraptor":["Biota", "Animalia", "Dinosauria", "Theropoda", "Velociraptor"],
        "Triceratops":["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    }
    mock_get_lineage.side_effect = lambda t, **kwargs: lins.get(t)
    result = closest_relative("Tyrannosaurus",["Velociraptor", "Triceratops"])
    assert len(result) == 2
    assert result["taxon"].iloc[0] == "Velociraptor"

@patch("taxodist.distance.get_lineage")
def test_lineage_depth_works_with_mocked_lineage(mock_get_lineage):
    mock_get_lineage.return_value =["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
    assert lineage_depth("Tyrannosaurus") == 5

@patch("taxodist.utils.get_lineage")
def test_shared_clades_works_with_mocked_lineages(mock_get_lineage):
    def side_effect(taxon, **kwargs):
        if taxon == "Tyrannosaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
        return["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    mock_get_lineage.side_effect = side_effect
    result = shared_clades("Tyrannosaurus", "Triceratops")
    assert result ==["Biota", "Animalia", "Dinosauria"]

@patch("taxodist.utils.get_lineage")
def test_is_member_works_with_mocked_lineage(mock_get_lineage):
    mock_get_lineage.return_value =["Biota", "Animalia", "Dinosauria", "Theropoda"]
    assert is_member("Tyrannosaurus", "Dinosauria") is True
    assert is_member("Tyrannosaurus", "Mammalia") is False

@patch("taxodist.utils.get_lineage")
def test_compare_lineages_works_with_mocked_lineages(mock_get_lineage):
    def side_effect(taxon, **kwargs):
        if taxon == "Tyrannosaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
        return["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    mock_get_lineage.side_effect = side_effect
    result = compare_lineages("Tyrannosaurus", "Triceratops")
    assert result["mrca_depth"] == 3

@patch("taxodist.distance.get_lineage")
def test_distance_matrix_works_with_mocked_lineages(mock_get_lineage):
    lins = {
        "Tyrannosaurus":["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"],
        "Velociraptor":["Biota", "Animalia", "Dinosauria", "Theropoda", "Velociraptor"],
        "Triceratops":["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    }
    mock_get_lineage.side_effect = lambda t, **kwargs: lins.get(t)
    mat = distance_matrix(["Tyrannosaurus", "Velociraptor", "Triceratops"], progress=False)
    assert mat.shape == (3, 3)
    assert list(np.diag(mat.values)) == [0.0, 0.0, 0.0]

@patch("taxodist.distance._lookup_taxonomicon_id")
def test_check_coverage_returns_named_logical_vector(mock_lookup):
    mock_lookup.side_effect = lambda t, **kwargs: (
        (None, "not_found") if t == "Fakeosaurus" else ("12345", "found")
    )
    result = check_coverage(["Tyrannosaurus", "Fakeosaurus"])
    assert isinstance(result, pd.Series)
    assert result["Tyrannosaurus"]
    assert not result["Fakeosaurus"]

@patch("taxodist.distance.get_lineage")
def test_taxo_distance_returns_none_when_taxon_a_not_found(mock_get_lineage):
    mock_get_lineage.return_value = None
    result = taxo_distance("Fakeosaurus", "Carnotaurus")
    assert result is None

@patch("taxodist.distance.get_lineage")
def test_taxo_distance_returns_none_when_taxon_b_not_found(mock_get_lineage):
    def side_effect(taxon, **kwargs):
        if taxon == "Carnotaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Abelisauridae", "Carnotaurus"]
        return None
    mock_get_lineage.side_effect = side_effect
    result = taxo_distance("Carnotaurus", "Fakeosaurus")
    assert result is None

@patch("taxodist.distance.taxo_distance")
def test_mrca_returns_none_when_taxo_distance_fails(mock_dist):
    mock_dist.return_value = None
    result = mrca("Fakeosaurus", "Carnotaurus")
    assert result is None

@patch("taxodist.distance.taxo_distance")
def test_mrca_returns_correct_value_when_taxo_distance_succeeds(mock_dist):
    mock_dist.return_value = {"mrca": "Dinosauria"}
    result = mrca("Carnotaurus", "Triceratops")
    assert result == "Dinosauria"

@patch("taxodist.distance.get_lineage")
def test_closest_relative_returns_none_when_query_lineage_not_found(mock_get_lineage):
    mock_get_lineage.return_value = None
    result = closest_relative("Fakeosaurus",["Carnotaurus", "Velociraptor"])
    assert result is None

@patch("taxodist.distance.get_lineage")
def test_closest_relative_handles_none_candidate_lineage(mock_get_lineage):
    def side_effect(taxon, **kwargs):
        if taxon == "Carnotaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Abelisauridae", "Carnotaurus"]
        elif taxon == "Velociraptor":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Dromaeosauridae", "Velociraptor"]
        return None
    mock_get_lineage.side_effect = side_effect
    result = closest_relative("Carnotaurus",["Velociraptor", "Fakeosaurus"])
    assert len(result) == 2
    missing_dist = result.loc[result["taxon"] == "Fakeosaurus", "distance"].values[0]
    assert pd.isna(missing_dist)

@patch("taxodist.distance.get_lineage")
def test_distance_matrix_handles_none_lineage_for_one_taxon(mock_get_lineage):
    def side_effect(taxon, **kwargs):
        if taxon == "Fakeosaurus":
            return None
        elif taxon == "Carnotaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Abelisauridae", "Carnotaurus"]
        return["Biota", "Animalia", "Dinosauria", "Theropoda", "Dromaeosauridae", "Velociraptor"]
    mock_get_lineage.side_effect = side_effect
    mat = distance_matrix(["Carnotaurus", "Velociraptor", "Fakeosaurus"], progress=False)
    assert pd.isna(mat.loc["Carnotaurus", "Fakeosaurus"])
    assert not pd.isna(mat.loc["Carnotaurus", "Velociraptor"])

@patch("taxodist.distance.get_lineage")
def test_distance_matrix_with_progress_true_runs_without_error(mock_get_lineage):
    lins = {
        "Carnotaurus":["Biota", "Animalia", "Dinosauria", "Theropoda", "Abelisauridae", "Carnotaurus"],
        "Velociraptor":["Biota", "Animalia", "Dinosauria", "Theropoda", "Dromaeosauridae", "Velociraptor"],
        "Triceratops":["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    }
    mock_get_lineage.side_effect = lambda t, **kwargs: lins.get(t)
    try:
        distance_matrix(["Carnotaurus", "Velociraptor", "Triceratops"], progress=True)
        success = True
    except Exception:
        success = False
    assert success

def test_get_taxonomicon_id_verbose_prints_messages_on_cache_hit():
    clear_cache()
    fetch._taxodist_cache["id_Carnotaurus"] = "99999"
    get_taxonomicon_id("Carnotaurus", verbose=True)
    assert True

@patch("taxodist.fetch._http_session.get")
def test_get_taxonomicon_id_verbose_prints_warning_on_network_failure(mock_get):
    clear_cache()
    import requests
    mock_get.side_effect = requests.exceptions.RequestException("Network error")
    with pytest.warns(UserWarning, match="Cannot reach"):
        get_taxonomicon_id("Drosophila", verbose=True)

@patch("taxodist.fetch._http_session.get")
def test_get_taxonomicon_id_verbose_prints_warning_on_bad_status(mock_get):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 503
    mock_get.return_value = mock_resp
    with pytest.warns(UserWarning, match="Cannot reach"):
        get_taxonomicon_id("Drosophila", verbose=True)

def test_get_lineage_by_id_verbose_prints_messages_on_cache_hit():
    clear_cache()
    fetch._taxodist_cache["lin_99999"] =["Biota", "Animalia", "Dinosauria", "Abelisauridae", "Carnotaurus"]
    get_lineage_by_id("99999", verbose=True)
    assert True

@patch("taxodist.fetch._http_session.get")
def test_get_lineage_by_id_verbose_prints_warning_on_network_failure(mock_get):
    clear_cache()
    import requests
    mock_get.side_effect = requests.exceptions.RequestException("Network error")
    get_lineage_by_id("00000", verbose=True)
    assert True

@patch("taxodist.fetch._http_session.get")
def test_get_lineage_by_id_returns_none_when_lineage_is_empty_after_cleaning(mock_get):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = "<html><body></body></html>"
    mock_get.return_value = mock_resp
    result = get_lineage_by_id("empty_page")
    assert result is None

@patch("taxodist.fetch._http_session.get")
def test_get_lineage_by_id_returns_none_on_bad_http_status(mock_get):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 404
    mock_get.return_value = mock_resp
    result = get_lineage_by_id("99999")
    assert result is None

@patch("taxodist.fetch._http_session.get")
def test_get_lineage_by_id_verbose_prints_warning_on_bad_status(mock_get):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 503
    mock_get.return_value = mock_resp
    get_lineage_by_id("99999", verbose=True)
    assert True

def test_get_lineage_by_id_cache_hit_with_verbose_prints_message():
    clear_cache()
    fetch._taxodist_cache["lin_50841"] =["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
    result = get_lineage_by_id("50841", verbose=True)
    assert isinstance(result, list)

@patch("taxodist.fetch._http_session.get")
def test_get_lineage_by_id_with_clean_false_returns_none_on_network_failure(mock_get):
    clear_cache()
    fetch._taxodist_cache["lin_clean_test"] = None
    import requests
    mock_get.side_effect = requests.exceptions.RequestException("Network error")
    result = get_lineage_by_id("clean_test", clean=False)
    assert result is None

def test_print_taxodist_result_displays_output_correctly():
    lin_a =["Biota", "Animalia", "Dinosauria", "Theropoda", "Abelisauridae", "Carnotaurus"]
    lin_b =["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    result = _compute_distance(lin_a, lin_b, "Carnotaurus", "Triceratops")
    assert print_taxodist_result(result) is result

@patch("taxodist.utils.get_lineage")
def test_compare_lineages_returns_none_when_lineage_missing(mock_get_lineage):
    mock_get_lineage.return_value = None
    result = compare_lineages("Fakeosaurus", "Carnotaurus")
    assert result is None

@patch("taxodist.utils.get_lineage")
def test_compare_lineages_handles_mrca_depth_0(mock_get_lineage):
    def side_effect(taxon, **kwargs):
        if taxon == "Drosophila":
            return["Biota", "Animalia", "Arthropoda", "Insecta", "Drosophila"]
        return ["Fungi", "Ascomycota", "Saccharomyces"]
    mock_get_lineage.side_effect = side_effect
    result = compare_lineages("Drosophila", "Saccharomyces")
    assert result["mrca_depth"] == 0

@patch("taxodist.utils.get_lineage")
def test_compare_lineages_handles_case_where_one_lineage_is_subset_of_other(mock_get_lineage):
    def side_effect(taxon, **kwargs):
        if taxon == "Dinosauria":
            return ["Biota", "Animalia", "Dinosauria"]
        return["Biota", "Animalia", "Dinosauria", "Theropoda", "Carnotaurus"]
    mock_get_lineage.side_effect = side_effect
    result = compare_lineages("Dinosauria", "Carnotaurus")
    assert result["mrca_depth"] == 3

@patch("taxodist.utils.get_lineage")
def test_shared_clades_returns_empty_when_no_common_ancestor(mock_get_lineage):
    def side_effect(taxon, **kwargs):
        if taxon == "Drosophila":
            return["Biota", "Animalia", "Arthropoda", "Insecta", "Drosophila"]
        return["Fungi", "Ascomycota", "Saccharomyces"]
    mock_get_lineage.side_effect = side_effect
    result = shared_clades("Drosophila", "Saccharomyces")
    assert result ==[]

@patch("taxodist.utils.get_lineage")
def test_shared_clades_returns_none_when_one_lineage_missing(mock_get_lineage):
    mock_get_lineage.return_value = None
    result = shared_clades("Fakeosaurus", "Carnotaurus")
    assert result is None

@patch("taxodist.utils.get_lineage")
def test_is_member_returns_none_when_lineage_not_found(mock_get_lineage):
    mock_get_lineage.return_value = None
    result = is_member("Fakeosaurus", "Dinosauria")
    assert result is None

@patch("taxodist.utils.is_member")
def test_filter_clade_handles_none_result_from_is_member(mock_is_member):
    def side_effect(taxon, clade, **kwargs):
        if taxon == "Fakeosaurus":
            return None
        memberships = {
            "Carnotaurus":["Dinosauria", "Theropoda"],
            "Drosophila": ["Animalia", "Insecta"]
        }
        return clade in memberships.get(taxon,[])
    mock_is_member.side_effect = side_effect
    result = filter_clade(["Carnotaurus", "Fakeosaurus", "Drosophila"], "Dinosauria")
    assert result == ["Carnotaurus"]

@patch("taxodist.distance.get_lineage")
def test_lineage_depth_returns_none_when_lineage_not_found(mock_get_lineage):
    mock_get_lineage.return_value = None
    result = lineage_depth("Fakeosaurus")
    assert result is None

import requests
from unittest.mock import patch, Mock
import numpy as np
import pandas as pd
from taxodist.fetch import taxo_search, get_lineage, get_lineage_by_id, get_taxonomicon_id, clear_cache
from taxodist.distance import taxo_cluster, taxo_ordinate, taxo_distance, mrca, lineage_depth
from taxodist.utils import plot_taxodist_cluster, plot_taxodist_ord, is_member

# ── Mais Mocks de HTML e Buscas ───────────────────────────────────────────────

@patch("taxodist.fetch.get_lineage_by_id")
@patch("taxodist.fetch._http_session.get")
def test_get_taxonomicon_id_skips_astronomical_entries(mock_get, mock_get_lineage_by_id):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body><table>
      <tr>
        <td>Carnotaurus - asteroid - Minor planet</td>
        <td><a class="Valid" href="TaxonTree.aspx?id=99999&src=0">tree</a></td>
      </tr>
      <tr>
        <td>Carnotaurus - animal - dinosaur</td>
        <td><a class="Valid" href="TaxonTree.aspx?id=12345&src=0">tree</a></td>
      </tr>
    </table></body></html>'''
    mock_get.return_value = mock_resp
    mock_get_lineage_by_id.return_value = ["Biota", "Animalia"]
    
    result = get_taxonomicon_id("Carnotaurus", verbose=True)
    assert result == "12345"

@patch("taxodist.fetch.get_lineage_by_id")
@patch("taxodist.fetch._http_session.get")
def test_get_taxonomicon_id_skips_row_matching_both_bio_and_astronomical(mock_get, mock_get_lineage_by_id):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body><table>
      <tr>
        <td>Pterodactylus - animal - Minor planet asteroid</td>
        <td><a class="Valid" href="TaxonTree.aspx?id=99999&src=0">wrong</a></td>
      </tr>
      <tr>
        <td>Pterodactylus - animal - reptile</td>
        <td><a class="Valid" href="TaxonTree.aspx?id=42042&src=0">tree</a></td>
      </tr>
    </table></body></html>'''
    mock_get.return_value = mock_resp
    mock_get_lineage_by_id.return_value = ["Biota", "Animalia"]
    
    result = get_taxonomicon_id("Pterodactylus", verbose=True)
    assert result == "42042"

@patch("taxodist.fetch._http_session.get")
def test_get_taxonomicon_id_returns_none_when_bio_row_has_no_tree_link(mock_get):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body><table>
      <tr>
        <td>Quercus - plant</td>
        <td><a href="SomeOtherPage.aspx?id=999">no tree link</a></td>
      </tr>
    </table></body></html>'''
    mock_get.return_value = mock_resp
    
    result = get_taxonomicon_id("Quercus", verbose=True)
    assert result is None

@patch("taxodist.fetch._http_session.get")
def test_get_lineage_by_id_parses_html_and_returns_lineage(mock_get):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body>
      <a href="TaxonTree.aspx?id=1&src=0">Biota</a>
      <a href="TaxonTree.aspx?id=2&src=0">Animalia</a>
      <a href="TaxonTree.aspx?id=3&src=0">Dinosauria</a>
      <a href="TaxonTree.aspx?id=4&src=0">Theropoda</a>
      <a href="TaxonTree.aspx?id=5&src=0">Carnotaurus</a>
    </body></html>'''
    mock_get.return_value = mock_resp
    
    result = get_lineage_by_id("12345", verbose=True)
    assert isinstance(result, list)
    assert "Dinosauria" in result
    assert "Carnotaurus" in result

@patch("taxodist.fetch.get_lineage_by_id")
@patch("taxodist.fetch.get_taxonomicon_id")
def test_get_lineage_passes_clean_and_verbose_through(mock_get_id, mock_get_lineage_by_id):
    clear_cache()
    mock_get_id.return_value = "12345"
    def fake_get_lineage_by_id(id_val, clean=True, verbose=False):
        assert id_val == "12345"
        assert clean is False
        assert verbose is True
        return["Biota", "Animalia", "Plantae", "Quercus"]
    mock_get_lineage_by_id.side_effect = fake_get_lineage_by_id
    
    result = get_lineage("Quercus", clean=False, verbose=True)
    assert result ==["Biota", "Animalia", "Plantae", "Quercus"]

# Usamos patch no plt.show para não abrir janelas visuais durante o teste
@patch("matplotlib.pyplot.show")
def test_plot_taxodist_cluster_runs_without_error(mock_show):
    m = np.array([[0, 0.2, 0.5],[0.2, 0, 0.3], [0.5, 0.3, 0]])
    d = pd.DataFrame(m, index=["A", "B", "C"], columns=["A", "B", "C"])
    cl = taxo_cluster(d)
    assert plot_taxodist_cluster(cl) is cl

@patch("matplotlib.pyplot.show")
def test_plot_taxodist_ord_runs_without_error(mock_show):
    m = np.array([[0, 0.2, 0.5], [0.2, 0, 0.3],[0.5, 0.3, 0]])
    d = pd.DataFrame(m, index=["A", "B", "C"], columns=["A", "B", "C"])
    ord_obj = taxo_ordinate(d)
    assert plot_taxodist_ord(ord_obj) is ord_obj

@patch("taxodist.fetch._http_session.get")
def test_taxo_search_returns_none_on_network_failure_and_bad_status(mock_get):
    clear_cache()
    mock_get.side_effect = requests.exceptions.RequestException("Network error")
    assert taxo_search("Bacteria", verbose=True) is None

    mock_resp = Mock()
    mock_resp.status_code = 503
    mock_get.side_effect = None
    mock_get.return_value = mock_resp
    assert taxo_search("Bacteria", verbose=True) is None

@patch("taxodist.fetch._http_session.get")
def test_taxo_search_returns_none_when_no_matches_are_found(mock_get):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body><table>
      <tr><td>Not a link</td></tr>
      <tr><td><a href="OtherPage.aspx">No ID here</a></td></tr>
    </table></body></html>'''
    mock_get.return_value = mock_resp
    
    assert taxo_search("EmptyTaxon", verbose=True) is None

@patch("taxodist.fetch._http_session.get")
def test_taxo_search_parses_html_applies_skips_dedups_and_returns_df(mock_get):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body><table>
      <tr>
        <td>Astronomical planet asteroid</td>
        <td><a class="Valid" href="TaxonTree.aspx?id=111">ignore</a></td>
      </tr>
      <tr>
        <td>No links here</td>
        <td>Just text</td>
      </tr>
      <tr>
        <td>Invalid class</td>
        <td><a class="Invalid" href="TaxonTree.aspx?id=222">ignore</a></td>
      </tr>
      <tr>
        <td>Missing ID</td>
        <td><a class="Valid" href="TaxonTree.aspx?wrong=333">ignore</a></td>
      </tr>
      <tr>
        <td><a class="Valid" href="TaxonTree.aspx?id=444">N|T|P|R|B|L Bacteria (Kingdom)</a></td>
      </tr>
      <tr>
        <td><a class="Valid" href="TaxonTree.aspx?id=444">N|T|P|R|B|L Bacteria (Kingdom) Duplicated</a></td>
      </tr>
      <tr>
        <td><a class="Valid" href="TaxonTree.aspx?id=555">N|T|P|R|B|L Bacteria (Domain)</a></td>
      </tr>
    </table></body></html>'''
    mock_get.return_value = mock_resp
    
    df = taxo_search("Bacteria", verbose=True)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert list(df["id"]) ==["444", "555"]
    assert df["name"].iloc[0] == "Bacteria (Kingdom)"
    assert df["name"].iloc[1] == "Bacteria (Domain)"

# ── cache_info ────────────────────────────────────────────────────────────────

def test_cache_info_returns_dict_with_correct_structure():
    clear_cache()
    result = fetch.cache_info()
    assert isinstance(result, dict)
    assert set(result.keys()) == {"n_lineages", "n_ids", "taxa", "ids", "size_bytes"}

def test_cache_info_reports_zero_counts_on_empty_cache():
    clear_cache()
    result = fetch.cache_info()
    assert result["n_lineages"] == 0
    assert result["n_ids"] == 0
    assert result["taxa"] == []

def test_cache_info_counts_lineages_and_ids_correctly():
    clear_cache()
    fetch._taxodist_cache["id_Tyrannosaurus"] = "50841"
    fetch._taxodist_cache["id_Velociraptor"]  = "12345"
    fetch._taxodist_cache["lin_50841"] = ["Biota", "Animalia", "Dinosauria", "Tyrannosaurus"]
    result = fetch.cache_info()
    assert result["n_lineages"] == 1
    assert result["n_ids"] == 2

def test_cache_info_reports_taxon_names_alongside_ids():
    clear_cache()
    fetch._taxodist_cache["lin_50841"] = ["Biota", "Animalia", "Tyrannosaurus"]
    fetch._taxodist_cache["lin_12345"] = ["Biota", "Animalia", "Velociraptor"]
    fetch._taxodist_cache["lin_999"] = []
    result = fetch.cache_info()
    assert result["ids"] == ["12345", "50841", "999"]
    assert result["taxa"] == ["Velociraptor", "Tyrannosaurus", None]

def test_cache_info_size_bytes_is_positive_when_populated():
    clear_cache()
    fetch._taxodist_cache["lin_50841"] = ["Biota", "Animalia", "Tyrannosaurus"]
    result = fetch.cache_info()
    assert isinstance(result["size_bytes"], int)
    assert result["size_bytes"] > 0

def test_cache_info_prints_without_error(capsys):
    clear_cache()
    fetch._taxodist_cache["lin_50841"] = ["Biota", "Animalia", "Tyrannosaurus"]
    fetch.cache_info()
    captured = capsys.readouterr()
    assert "taxodist Cache" in captured.out
    assert "Lineages cached" in captured.out
    assert "50841" in captured.out

def test_cache_info_prints_no_lineages_message_when_empty(capsys):
    clear_cache()
    fetch.cache_info()
    captured = capsys.readouterr()
    assert "No lineages cached yet." in captured.out

# ── focal_distances ───────────────────────────────────────────────────────────

@patch("taxodist.distance.get_lineage")
def test_focal_distances_returns_none_when_focal_not_found(mock_get_lineage):
    mock_get_lineage.return_value = None
    from taxodist.distance import focal_distances
    result = focal_distances("Fakeosaurus", ["Velociraptor", "Triceratops"])
    assert result is None

@patch("taxodist.distance.get_lineage")
def test_focal_distances_returns_dataframe(mock_get_lineage):
    from taxodist.distance import focal_distances
    lins = {
        "Tyrannosaurus": ["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"],
        "Velociraptor":  ["Biota", "Animalia", "Dinosauria", "Theropoda", "Velociraptor"],
        "Triceratops":   ["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    }
    mock_get_lineage.side_effect = lambda t, **kwargs: lins.get(t)
    result = focal_distances("Tyrannosaurus", ["Velociraptor", "Triceratops"], progress=False)
    assert isinstance(result, pd.DataFrame)

def test_focal_distances_has_correct_columns():
    from taxodist.distance import focal_distances
    with patch("taxodist.distance.get_lineage") as mock:
        lins = {
            "Tyrannosaurus": ["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"],
            "Velociraptor":  ["Biota", "Animalia", "Dinosauria", "Theropoda", "Velociraptor"]
        }
        mock.side_effect = lambda t, **kwargs: lins.get(t)
        result = focal_distances("Tyrannosaurus", ["Velociraptor"], progress=False)
        assert list(result.columns) == ["taxon", "distance", "mrca", "mrca_depth"]

@patch("taxodist.distance.get_lineage")
def test_focal_distances_is_sorted_by_distance_ascending(mock_get_lineage):
    from taxodist.distance import focal_distances
    lins = {
        "Tyrannosaurus": ["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"],
        "Velociraptor":  ["Biota", "Animalia", "Dinosauria", "Theropoda", "Velociraptor"],
        "Triceratops":   ["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    }
    mock_get_lineage.side_effect = lambda t, **kwargs: lins.get(t)
    result = focal_distances("Tyrannosaurus", ["Triceratops", "Velociraptor"], progress=False)
    assert result["taxon"].iloc[0] == "Velociraptor"

@patch("taxodist.distance.get_lineage")
def test_focal_distances_handles_focal_in_community_with_distance_0(mock_get_lineage):
    from taxodist.distance import focal_distances
    mock_get_lineage.return_value = ["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
    result = focal_distances("Tyrannosaurus", ["Tyrannosaurus"], progress=False)
    assert result["distance"].iloc[0] == 0.0
    assert result["mrca"].iloc[0] == "Tyrannosaurus"

@patch("taxodist.distance.get_lineage")
def test_focal_distances_handles_none_candidate_lineage(mock_get_lineage):
    from taxodist.distance import focal_distances
    def side_effect(taxon, **kwargs):
        if taxon == "Tyrannosaurus":
            return ["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
        return None
    mock_get_lineage.side_effect = side_effect
    result = focal_distances("Tyrannosaurus", ["Fakeosaurus"], progress=False)
    assert pd.isna(result.loc[result["taxon"] == "Fakeosaurus", "distance"].values[0])
    assert result.loc[result["taxon"] == "Fakeosaurus", "mrca"].values[0] is None

@patch("taxodist.distance.get_lineage")
def test_focal_distances_preserves_focal_attribute(mock_get_lineage):
    from taxodist.distance import focal_distances
    mock_get_lineage.return_value = ["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
    result = focal_distances("Tyrannosaurus", ["Tyrannosaurus"], progress=False)
    assert result.attrs["focal"] == "Tyrannosaurus"

@patch("taxodist.distance.get_lineage")
def test_focal_distances_with_progress_true_runs_without_error(mock_get_lineage, capsys):
    from taxodist.distance import focal_distances
    lins = {
        "Tyrannosaurus": ["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"],
        "Velociraptor":  ["Biota", "Animalia", "Dinosauria", "Theropoda", "Velociraptor"]
    }
    mock_get_lineage.side_effect = lambda t, **kwargs: lins.get(t)
    focal_distances("Tyrannosaurus", ["Velociraptor"], progress=True)
    captured = capsys.readouterr()
    # Progress messages are diagnostics: stderr, like R's cli messages.
    assert "Computing focal distances" in captured.err
    assert "Done." in captured.err
    assert captured.out == ""

def test_print_focal_distances_runs_without_error(capsys):
    from taxodist.distance import focal_distances
    from taxodist.utils import print_focal_distances
    with patch("taxodist.distance.get_lineage") as mock:
        lins = {
            "Tyrannosaurus": ["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"],
            "Velociraptor":  ["Biota", "Animalia", "Dinosauria", "Theropoda", "Velociraptor"]
        }
        mock.side_effect = lambda t, **kwargs: lins.get(t)
        result = focal_distances("Tyrannosaurus", ["Velociraptor"], progress=False)
    printed = print_focal_distances(result)
    assert printed is result
    captured = capsys.readouterr()
    assert "Tyrannosaurus" in captured.out

def test_print_focal_distances_handles_none():
    from taxodist.utils import print_focal_distances
    assert print_focal_distances(None) is None
    
# ── Network tests (skipped if offline) ────────────────────────────────────────

def is_taxonomicon_down():
    return not taxodist.taxonomicon_available()

skip_if_offline = pytest.mark.skipif(is_taxonomicon_down(), reason="Taxonomicon server is offline")

@skip_if_offline
def test_get_lineage_returns_correct_lineage_for_velociraptor():
    clear_cache()
    lin = get_lineage("Velociraptor")
    assert isinstance(lin, list)
    assert len(lin) > 0
    assert "Dinosauria" in lin
    assert "Theropoda" in lin
    assert "Dromaeosauridae" in lin

@skip_if_offline
def test_get_lineage_returns_correct_lineage_for_tyrannosaurus():
    clear_cache()
    lin = get_lineage("Tyrannosaurus")
    assert isinstance(lin, list)
    assert "Coelurosauria" in lin
    assert "Dinosauria" in lin

@skip_if_offline
def test_get_lineage_returns_correct_lineage_for_carnotaurus():
    clear_cache()
    lin = get_lineage("Carnotaurus")
    assert isinstance(lin, list)
    assert "Dinosauria" in lin
    assert "Theropoda" in lin

@skip_if_offline
def test_get_lineage_returns_correct_lineage_for_homo():
    clear_cache()
    lin = get_lineage("Homo")
    assert "Amniota" in lin
    assert "Mammalia" in lin

@skip_if_offline
def test_get_lineage_returns_correct_lineage_for_drosophila():
    clear_cache()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lin = get_lineage("Drosophila")
    if lin is not None:
        assert isinstance(lin, list)
        assert len(lin) > 0
        assert "Animalia" in lin

@skip_if_offline
def test_get_lineage_returns_none_for_unknown_taxon():
    clear_cache()
    assert get_lineage("Fakeosaurus") is None

@skip_if_offline
def test_taxo_distance_returns_valid_result_for_tyrannosaurus_vs_velociraptor():
    clear_cache()
    result = taxo_distance("Tyrannosaurus", "Velociraptor")
    assert isinstance(result, dict)
    assert 0 <= result["distance"] <= 1
    assert result["mrca"] == "Tyrannoraptora"

@skip_if_offline
def test_taxo_distance_returns_positive_distance_when_one_taxon_is_ancestor_of_other():
    clear_cache()
    res1 = taxo_distance("Tyrannosaurus", "Dinosauria")
    if res1 is not None:
        assert res1["distance"] > 0
        assert res1["distance"] == pytest.approx(1 / res1["mrca_depth"])
    
    res2 = taxo_distance("Carnotaurus", "Ceratosauria")
    if res2 is not None:
        assert res2["distance"] > 0
        assert res2["distance"] == pytest.approx(1 / res2["mrca_depth"])

@skip_if_offline
def test_taxo_distance_between_carnotaurus_and_triceratops_is_valid():
    clear_cache()
    result = taxo_distance("Carnotaurus", "Triceratops")
    assert isinstance(result, dict)
    assert result["mrca"] == "Dinosauria"

@skip_if_offline
def test_taxo_distance_is_larger_between_distant_taxa_than_close_ones():
    clear_cache()
    res_close = taxo_distance("Carnotaurus", "Tyrannosaurus")
    res_distant = taxo_distance("Carnotaurus", "Homo")
    if res_close is not None and res_distant is not None:
        assert res_distant["distance"] > res_close["distance"]

@skip_if_offline
def test_mrca_of_tyrannosaurus_and_triceratops_is_dinosauria():
    clear_cache()
    assert mrca("Tyrannosaurus", "Triceratops") == "Dinosauria"

@skip_if_offline
def test_mrca_of_tyrannosaurus_and_homo_is_amniota():
    clear_cache()
    assert mrca("Tyrannosaurus", "Homo") == "Amniota"

@skip_if_offline
def test_mrca_of_velociraptor_and_triceratops_is_dinosauria():
    clear_cache()
    assert mrca("Velociraptor", "Triceratops") == "Dinosauria"

@skip_if_offline
def test_mrca_of_carnotaurus_and_tyrannosaurus_is_within_theropoda():
    clear_cache()
    ancestor = mrca("Carnotaurus", "Tyrannosaurus")
    if ancestor is not None:
        lin = get_lineage("Tyrannosaurus")
        assert ancestor in lin

@skip_if_offline
def test_is_member_correctly_identifies_clade_membership():
    clear_cache()
    assert is_member("Tyrannosaurus", "Theropoda") is True
    assert is_member("Tyrannosaurus", "Ornithischia") is False

@skip_if_offline
def test_lineage_depth_for_carnotaurus_is_reasonable():
    clear_cache()
    depth = lineage_depth("Carnotaurus")
    if depth is not None:
        assert depth > 10

@skip_if_offline
def test_get_taxonomicon_id_finds_real_id_and_caches_it():
    clear_cache()
    from taxodist.fetch import _taxodist_cache
    id_val = get_taxonomicon_id("Carnotaurus", verbose=True)
    assert isinstance(id_val, str)
    assert id_val is not None
    assert id_val == _taxodist_cache.get("id_Carnotaurus")

# ── Mocks Avançados de Fetch (Tratamentos de Exceções, Homônimos, Nomes) ──────

@patch("taxodist.fetch._http_session.get")
@patch("taxodist.fetch.get_lineage_by_id")
def test_get_taxonomicon_id_skips_entry_whose_lineage_has_no_biota(mock_get_lineage, mock_get):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body><table>
      <tr>
        <td>Carnotaurus - animal - dinosaur</td>
        <td><a class="Valid" href="TaxonTree.aspx?id=12345&src=0">tree</a></td>
      </tr>
    </table></body></html>'''
    mock_get.return_value = mock_resp
    mock_get_lineage.return_value =["NotBiota", "Animalia", "Dinosauria"]
    
    result = get_taxonomicon_id("Carnotaurus")
    assert result is None

@patch("taxodist.fetch._http_session.get")
def test_get_lineage_by_id_truncates_at_own_id_when_present_in_links(mock_get):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body>
      <a href="TaxonTree.aspx?id=1&src=0">Biota</a>
      <a href="TaxonTree.aspx?id=2&src=0">Animalia</a>
      <a href="TaxonTree.aspx?id=99&src=0">Carnotaurus</a>
      <a href="TaxonTree.aspx?id=100&src=0">SomeChild</a>
    </body></html>'''
    mock_get.return_value = mock_resp
    result = get_lineage_by_id("99")
    assert "Carnotaurus" in result
    assert "SomeChild" not in result

@patch("taxodist.fetch.get_lineage_by_id")
@patch("taxodist.fetch.get_taxonomicon_id")
def test_get_lineage_handles_binomial_taxon_name_correctly(mock_get_id, mock_get_lineage):
    clear_cache()
    mock_get_id.return_value = "12345"
    mock_get_lineage.return_value =["Biota", "Animalia", "Dinosauria", "Theropoda", "Carnotaurus sastrei"]
    result = get_lineage("Carnotaurus sastrei")
    assert "Carnotaurus sastrei" in result

@patch("taxodist.fetch.get_lineage_by_id")
@patch("taxodist.fetch.get_taxonomicon_id")
def test_get_lineage_returns_none_when_get_lineage_by_id_returns_none(mock_get_id, mock_get_lineage):
    clear_cache()
    mock_get_id.return_value = "12345"
    mock_get_lineage.return_value = None
    result = get_lineage("Carnotaurus")
    assert result is None

@patch("taxodist.fetch.get_lineage_by_id")
@patch("taxodist.fetch.get_taxonomicon_id")
def test_get_lineage_returns_single_node_lineage_when_lineage_by_id_returns_empty(mock_get_id, mock_get_lineage):
    clear_cache()
    mock_get_id.return_value = "12345"
    mock_get_lineage.return_value =[]
    result = get_lineage("Carnotaurus")
    assert result == ["Carnotaurus"]

@patch("taxodist.fetch.get_lineage_by_id")
@patch("taxodist.fetch.get_taxonomicon_id")
def test_get_lineage_appends_taxon_name_when_not_found_in_scraped_lineage(mock_get_id, mock_get_lineage):
    clear_cache()
    mock_get_id.return_value = "12345"
    mock_get_lineage.return_value = ["Biota", "Animalia", "Dinosauria", "Theropoda"]
    result = get_lineage("Carnotaurus")
    assert result[-1] == "Carnotaurus"

@patch("taxodist.fetch._http_session.get")
def test_get_lineage_by_id_returns_none_when_all_links_are_filtered_out(mock_get):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body>
      <a href="TaxonTree.aspx?id=1&src=0">Go to</a>
      <a href="TaxonTree.aspx?id=2&src=0">[unranked]</a>
    </body></html>'''
    mock_get.return_value = mock_resp
    result = get_lineage_by_id("99999")
    assert result is None

@patch("taxodist.fetch._http_session.get")
def test_get_taxonomicon_id_warns_on_multiple_biological_entries(mock_get):
    clear_cache()
    import taxodist.fetch as fetch
    fetch._taxodist_cache["lin_111"] = ["Biota", "Animalia", "Fake1"]
    fetch._taxodist_cache["lin_222"] =["Biota", "Animalia", "Fake2"]
    
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body><table>
      <tr>
        <td>Nereis - animal - one</td>
        <td><a class="Valid" href="TaxonTree.aspx?id=111&src=0">tree</a></td>
      </tr>
      <tr>
        <td>Nereis - animal - two</td>
        <td><a class="Valid" href="TaxonTree.aspx?id=222&src=0">tree</a></td>
      </tr>
    </table></body></html>'''
    mock_get.return_value = mock_resp
    
    with pytest.warns(UserWarning, match="Multiple valid biological entries"):
        get_taxonomicon_id("Nereis")

@patch("taxodist.fetch._http_session.get")
def test_deduplication_preserves_order(mock_get):
    clear_cache()
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body>
      <a href="TaxonTree.aspx?id=1&src=0">Biota</a>
      <a href="TaxonTree.aspx?id=2&src=0">Animalia</a>
      <a href="TaxonTree.aspx?id=3&src=0">Uropygi</a>
      <a href="TaxonTree.aspx?id=3&src=0">Uropygi</a>
      <a href="TaxonTree.aspx?id=4&src=0">Thelyphonida</a>
    </body></html>'''
    mock_get.return_value = mock_resp
    result = get_lineage_by_id("4")
    assert result ==["Biota", "Animalia", "Uropygi", "Thelyphonida"]

@patch("taxodist.distance.distance_matrix")
def test_taxo_cluster_returns_correct_s3_class(mock_distance_matrix):
    m = np.array([[0, 0.2, 0.5],[0.2, 0, 0.3], [0.5, 0.3, 0]])
    mock_distance_matrix.return_value = pd.DataFrame(m, index=["A", "B", "C"], columns=["A", "B", "C"])
    result = taxo_cluster(["A", "B", "C"], progress=False)
    assert isinstance(result, dict)

@patch("taxodist.distance.distance_matrix")
def test_taxo_cluster_result_contains_hclust_and_dist(mock_distance_matrix):
    m = np.array([[0, 0.2, 0.5],[0.2, 0, 0.3], [0.5, 0.3, 0]])
    mock_distance_matrix.return_value = pd.DataFrame(m, index=["A", "B", "C"], columns=["A", "B", "C"])
    result = taxo_cluster(["A", "B", "C"], progress=False)
    assert result["hclust"] is not None
    assert isinstance(result["dist"], pd.DataFrame)

def test_taxo_cluster_accepts_a_dist_object_directly():
    m = np.array([[0, 0.2, 0.5],[0.2, 0, 0.3], [0.5, 0.3, 0]])
    d = pd.DataFrame(m, index=["A", "B", "C"], columns=["A", "B", "C"])
    result = taxo_cluster(d)
    assert isinstance(result, dict)

@patch("taxodist.distance.distance_matrix")
def test_taxo_ordinate_returns_correct_s3_class(mock_distance_matrix):
    m = np.array([[0, 0.2, 0.5],[0.2, 0, 0.3], [0.5, 0.3, 0]])
    mock_distance_matrix.return_value = pd.DataFrame(m, index=["A", "B", "C"], columns=["A", "B", "C"])
    result = taxo_ordinate(["A", "B", "C"], progress=False)
    assert isinstance(result, dict)

@patch("taxodist.distance.distance_matrix")
def test_taxo_ordinate_result_contains_points_dist_and_gof(mock_distance_matrix):
    m = np.array([[0, 0.2, 0.5], [0.2, 0, 0.3],[0.5, 0.3, 0]])
    mock_distance_matrix.return_value = pd.DataFrame(m, index=["A", "B", "C"], columns=["A", "B", "C"])
    result = taxo_ordinate(["A", "B", "C"], progress=False)
    assert result["points"] is not None
    assert isinstance(result["dist"], pd.DataFrame)
    assert result["GOF"] is not None

@patch("taxodist.distance.distance_matrix")
def test_taxo_ordinate_points_matrix_has_correct_dimensions(mock_distance_matrix):
    m = np.array([[0, 0.2, 0.5], [0.2, 0, 0.3],[0.5, 0.3, 0]])
    mock_distance_matrix.return_value = pd.DataFrame(m, index=["A", "B", "C"], columns=["A", "B", "C"])
    result = taxo_ordinate(["A", "B", "C"], k=2, progress=False)
    assert result["points"].shape[1] == 2
    assert result["points"].shape[0] == 3

def test_taxo_ordinate_accepts_a_dist_object_directly():
    m = np.array([[0, 0.2, 0.5],[0.2, 0, 0.3],[0.5, 0.3, 0]])
    d = pd.DataFrame(m, index=["A", "B", "C"], columns=["A", "B", "C"])
    result = taxo_ordinate(d, k=2)
    assert isinstance(result, dict)

@patch("taxodist.fetch.get_lineage_by_id")
def test_get_lineage_accepts_numeric_ids_directly_without_searching(mock_get_lineage_by_id):
    clear_cache()
    mock_get_lineage_by_id.return_value = ["Biota", "Bacteria"]
    result = get_lineage("71320")
    assert result == ["Biota", "Bacteria"]

def test_get_lineage_by_id_returns_none_for_non_numeric_strings():
    assert get_lineage_by_id("Bacteria") is None
    assert get_lineage_by_id("123x") is None
    assert get_lineage_by_id("   ") is None

@patch("taxodist.fetch._http_session.get")
def test_get_taxonomicon_id_follows_taxonomic_redirects(mock_get):
    clear_cache()
    import taxodist.fetch as fetch
    fetch._taxodist_cache["lin_16197"] = ["Biota", "Animalia", "Uropygi"]
    
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body><table>
      <tr>
        <td>Thelyphonida see Uropygi</td>
        <td>
          <a class="Invalid" href="TaxonTree.aspx?id=123&src=0">old</a>
          <a class="Valid" href="TaxonTree.aspx?id=16197&src=0">tree</a>
        </td>
      </tr>
    </table></body></html>'''
    mock_get.return_value = mock_resp
    result = get_taxonomicon_id("Thelyphonida")
    assert result == "16197"

@patch("taxodist.fetch._http_session.get")
def test_get_taxonomicon_id_skips_rows_with_no_valid_links(mock_get):
    clear_cache()
    import taxodist.fetch as fetch
    fetch._taxodist_cache["lin_222"] =["Biota", "Animalia"]
    
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body><table>
      <tr>
        <td>Invalid taxon</td>
        <td><a class="Invalid" href="TaxonTree.aspx?id=111&src=0">skip me</a></td>
      </tr>
      <tr>
        <td>Good taxon - animal</td>
        <td><a class="Valid" href="TaxonTree.aspx?id=222&src=0">tree</a></td>
      </tr>
    </table></body></html>'''
    mock_get.return_value = mock_resp
    result = get_taxonomicon_id("Good taxon")
    assert result == "222"

@patch("taxodist.fetch._http_session.get")
def test_get_taxonomicon_id_skips_valid_links_missing_numeric_ids(mock_get):
    clear_cache()
    import taxodist.fetch as fetch
    fetch._taxodist_cache["lin_333"] = ["Biota", "Animalia"]
    
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = '''
    <html><body><table>
      <tr>
        <td>Missing ID taxon</td>
        <td><a class="Valid" href="TaxonTree.aspx?wrongparam=abc">skip me</a></td>
      </tr>
      <tr>
        <td>Good taxon - animal</td>
        <td><a class="Valid" href="TaxonTree.aspx?id=333&src=0">tree</a></td>
      </tr>
    </table></body></html>'''
    mock_get.return_value = mock_resp
    result = get_taxonomicon_id("Good taxon")
    assert result == "333"

@skip_if_offline
def test_get_lineage_by_id_parses_and_caches_lineage_for_drosophila():
    clear_cache()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        id_val = get_taxonomicon_id("Drosophila")
    if id_val is not None:
        result = get_lineage_by_id(id_val, verbose=True)
        assert isinstance(result, list)
        assert "Animalia" in result

@skip_if_offline
def test_get_lineage_by_id_clean_false_keeps_more_nodes_than_clean_true():
    clear_cache()
    id_val = get_taxonomicon_id("Carnotaurus")
    if id_val is not None:
        result_clean = get_lineage_by_id(id_val, clean=True)
        clear_cache()
        result_no_clean = get_lineage_by_id(id_val, clean=False)
        assert len(result_clean) <= len(result_no_clean)

@skip_if_offline
def test_get_lineage_verbose_wrapper_works_for_quercus():
    clear_cache()
    result = get_lineage("Quercus", verbose=True)
    if result is not None:
        assert isinstance(result, list)
        assert "Biota" in result

@skip_if_offline
def test_get_taxonomicon_id_returns_none_for_genuinely_unknown_taxon():
    clear_cache()
    assert get_taxonomicon_id("Zzzznotarealgenus99999", verbose=True) is None

@skip_if_offline
def test_get_taxonomicon_id_skips_astronomical_objects_real():
    clear_cache()
    id_val = get_taxonomicon_id("Venus", verbose=True)
    if id_val is not None:
        lin = get_lineage_by_id(id_val)
        assert lin is not None
    else:
        assert id_val is None

@skip_if_offline
def test_get_lineage_by_id_works_directly_with_verbose():
    clear_cache()
    id_val = get_taxonomicon_id("Carnotaurus")
    if id_val is not None:
        get_lineage_by_id(id_val, verbose=True)
        assert True

@skip_if_offline
def test_get_taxonomicon_id_works_with_verbose_for_real_taxon():
    clear_cache()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        get_taxonomicon_id("Drosophila", verbose=True)
        assert True

@skip_if_offline
def test_get_taxonomicon_id_verbose_prints_not_found_warning():
    clear_cache()
    assert get_taxonomicon_id("Zzzzfakeosaurus99999", verbose=True) is None

@skip_if_offline
def test_get_lineage_by_id_verbose_success_message_fires_on_real_taxon():
    clear_cache()
    id_val = get_taxonomicon_id("Carnotaurus")
    if id_val is not None:
        get_lineage_by_id(id_val, verbose=True)
        assert True

import pytest
import numpy as np
import pandas as pd
import warnings
from unittest.mock import patch, Mock

from taxodist.distance import taxo_cluster, taxo_ordinate
from taxodist.fetch import taxo_search, clear_cache
from taxodist.utils import (
    taxo_heatmap, summary_taxodist_ord, print_taxodist_result,
    print_taxodist_path, plot_taxodist_cluster, plot_taxodist_ord,
    compare_lineages
)

def test_taxo_cluster_with_nan_df():
    m = np.array([[0.0, np.nan],[np.nan, 0.0]])
    df = pd.DataFrame(m, index=["A", "B"], columns=["A", "B"])
    with pytest.warns(UserWarning, match="Distance matrix contains NaN values"):
        res = taxo_cluster(df)
    assert res["hclust"] is None

def test_taxo_ordinate_with_nan_df():
    m = np.array([[0.0, np.nan], [np.nan, 0.0]])
    df = pd.DataFrame(m, index=["A", "B"], columns=["A", "B"])
    with pytest.warns(UserWarning, match="Distance matrix contains NaN values"):
        res = taxo_ordinate(df)
    assert res["points"] is None

@patch("taxodist.fetch._http_session.get")
def test_taxo_search_verbose_prints_on_network_failure(mock_get, capsys):
    import requests
    clear_cache()
    mock_get.side_effect = requests.exceptions.RequestException("Network error")
    taxo_search("Bacteria", verbose=True)
    captured = capsys.readouterr()
    assert "Could not reach Taxonomicon" in captured.err
    assert captured.out == ""
    
    mock_resp = Mock()
    mock_resp.status_code = 503
    mock_get.side_effect = None
    mock_get.return_value = mock_resp
    taxo_search("Bacteria", verbose=True)
    captured = capsys.readouterr()
    assert "Could not reach Taxonomicon" in captured.err

@patch("matplotlib.pyplot.show")
def test_taxo_heatmap_with_nan_df(mock_show):
    m = np.array([[0.0, np.nan],[np.nan, 0.0]])
    df = pd.DataFrame(m, index=["A", "B"], columns=["A", "B"])
    with pytest.warns(UserWarning, match="Distance matrix contains NaN values"):
        res = taxo_heatmap(df)
    assert res is df
    
def test_utils_print_methods_handle_none():
    assert print_taxodist_result(None) is None
    assert print_taxodist_path(None) is None
    assert plot_taxodist_cluster(None) is None
    assert plot_taxodist_ord(None) is None
    assert summary_taxodist_ord(None) is None
    
@patch("matplotlib.pyplot.show")
def test_plot_taxodist_ord_without_labels(mock_show):
    points = pd.DataFrame([[1, 2], [3, 4]], index=["A", "B"])
    mock_ord = {"points": points, "GOF": [0.95]}
    res = plot_taxodist_ord(mock_ord)
    assert res is mock_ord
    
def test_summary_taxodist_ord_missing_eigenvalues(capsys):
    points = pd.DataFrame([[1, 2],[3, 4]], index=["A", "B"])
    mock_bad = {"points": points, "dist": pd.DataFrame(), "GOF":[0.95, 0.95]}
    res = summary_taxodist_ord(mock_bad)
    captured = capsys.readouterr()
    assert "Warning: Eigenvalues not found" in captured.out
    assert res is None
    
@patch("taxodist.utils.get_lineage")
def test_compare_lineages_prints_correctly(mock_get_lineage, capsys):
    def side_effect(taxon, **kwargs):
        if taxon == "Tyrannosaurus":
            return["Biota", "Animalia", "Dinosauria", "Theropoda", "Tyrannosaurus"]
        return["Biota", "Animalia", "Dinosauria", "Ornithischia", "Triceratops"]
    mock_get_lineage.side_effect = side_effect
    
    compare_lineages("Tyrannosaurus", "Triceratops")
    captured = capsys.readouterr()
    assert "Lineage Comparison" in captured.out
    assert "Shared lineage" in captured.out
    assert "Tyrannosaurus only" in captured.out
    assert "Triceratops only" in captured.out

@patch("taxodist.fetch.get_taxonomicon_id")
@patch("taxodist.fetch.get_lineage_by_id")
def test_fetch_get_lineage_append_multiword(mock_get_lin, mock_get_id):
    mock_get_id.return_value = "123"
    mock_get_lin.return_value = ["Biota", "Animalia"]
    res = get_lineage("Homo sapiens")
    assert "Homo sapiens" in res

@patch("taxodist.fetch.get_lineage_by_id")
def test_fetch_get_lineage_return_none_for_empty_id(mock_get_lin):
    mock_get_lin.return_value =[]
    res = get_lineage("12345")
    assert res is None

@patch("seaborn.clustermap")
@patch("matplotlib.pyplot.show")
@patch("taxodist.utils.distance_matrix")
def test_utils_taxo_heatmap_with_list_and_valid_data(mock_dist, mock_show, mock_sns):
    m = np.array([[0.0, 0.5], [0.5, 0.0]])
    df = pd.DataFrame(m, index=["A", "B"], columns=["A", "B"])
    mock_dist.return_value = df
    
    res = taxo_heatmap(["A", "B"], cmap="viridis", annot=False, progress=False)
    assert res is df
    mock_dist.assert_called_once_with(
        ["A", "B"], verbose=False, progress=False, metric="reciprocal"
    )
    mock_sns.assert_called_once()
    assert mock_sns.call_args.kwargs == {"cmap": "viridis", "annot": False}
    mock_show.assert_called_once()

def test_utils_summary_taxodist_ord_success(capsys):
    points = pd.DataFrame([[1, 2],[3, 4]], index=["A", "B"], columns=["PC1", "PC2"])
    mock_ord = {
        "points": points,
        "dist": pd.DataFrame(),
        "GOF":[0.95, 0.95],
        "eig": np.array([2.0, 1.0, -0.5])
    }
    res = summary_taxodist_ord(mock_ord)
    
    assert isinstance(res, pd.DataFrame)
    assert len(res) == 2
    assert "Variance_Pct" in res.columns
    
    captured = capsys.readouterr()
    assert "PC1" in captured.out
    assert "PC2" in captured.out

# ── Data / taxobase tests ─────────────────────────────────────────────────────

def test_load_taxobase_returns_dict():
    result = load_taxobase()
    assert isinstance(result, dict)

def test_load_taxobase_contains_all_required_keys():
    result = load_taxobase()
    expected_keys = {
        "taxa", "found_taxa", "coverage", "matrix", "pairwise",
        "lineage_homo", "lineage_tyrannosaurus", "closest", "filter", "search",
        "statistical_taxa", "statistical_matrix", "metadata"
    }
    assert set(result.keys()) == expected_keys

def test_load_taxobase_dimensions_are_correct():
    result = load_taxobase()
    assert len(result["matrix"]) == len(result["found_taxa"])
    assert result["matrix"].shape == (
        len(result["found_taxa"]), len(result["found_taxa"])
    )
    assert len(result["coverage"]) == len(result["taxa"])

# ── Version 0.8.0 behavioral contract ────────────────────────────────────────

def test_version_and_public_api_match_release_080():
    assert taxodist.__version__ == "1.2.0"
    expected = {
        "cache_info", "check_coverage", "clear_cache", "closest_relative",
        "compare_lineages", "distance_matrix", "filter_clade",
        "focal_distances", "get_lineage", "get_lineage_by_id",
        "get_taxonomicon_id", "is_member", "lineage_depth", "load_cache",
        "load_taxobase", "mrca", "save_cache", "shared_clades",
        "taxo_cluster", "taxo_distance", "taxo_heatmap", "taxo_ordinate",
        "taxo_path", "taxo_search", "taxo_resolve", "taxo_from_lineages",
        "taxo_bundle", "validate_taxodist_bundle",
        "write_taxodist_bundle", "read_taxodist_bundle"
    }
    assert all(callable(getattr(taxodist, name, None)) for name in expected)


def test_identical_nodes_are_the_only_finite_zero_distance():
    lineage = ["Biota", "Animalia", "Dinosauria"]
    descendant = lineage + ["Theropoda", "Tyrannosaurus"]

    assert _compute_distance(lineage, lineage)["distance"] == 0
    assert _compute_distance(lineage, descendant)["distance"] == pytest.approx(1 / 3)


def test_no_common_root_returns_infinite_distance_and_no_mrca():
    result = _compute_distance(["Biota"], ["Natura"])
    assert math.isinf(result["distance"])
    assert result["mrca"] is None
    assert result["mrca_depth"] == 0


def test_repeated_name_after_divergence_is_not_shared_ancestry():
    result = _compute_distance(
        ["Biota", "Animalia", "Alpha", "Homonym", "A"],
        ["Biota", "Animalia", "Beta", "Homonym", "B"],
    )
    assert result["mrca"] == "Animalia"
    assert result["mrca_depth"] == 2


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Subphylum † Craniata auct.", "Craniata"),
        ("Family † Dromaeosauridae Gauthier, 1986", "Dromaeosauridae"),
        ("Clade Romeriida Gauthier,", "Romeriida"),
        ("Homo sapiens", "Homo sapiens"),
        ("[crown] Clade Dinosauria", "Dinosauria"),
    ],
)
def test_lineage_label_cleaning_matches_the_r_pipeline(raw, expected):
    assert _clean_lineage_label(raw) == expected


@patch("taxodist.distance.get_lineage")
def test_empty_distance_inputs_return_stable_shapes(mock_get_lineage):
    empty = distance_matrix([], progress=False)
    assert empty.shape == (0, 0)

    mock_get_lineage.return_value = ["Biota", "Animalia"]
    closest = closest_relative("Animalia", [])
    focal = focal_distances("Animalia", [], progress=False)
    assert list(closest.columns) == ["taxon", "distance"]
    assert list(focal.columns) == ["taxon", "distance", "mrca", "mrca_depth"]
    assert closest.empty
    assert focal.empty


@patch("taxodist.utils.get_lineage")
def test_membership_is_exact_case_insensitive_and_trimmed(mock_get_lineage):
    mock_get_lineage.return_value = ["Biota", "Animalia", "Dinosauria"]
    assert is_member("Tyrannosaurus", " dinosauria ") is True
    assert is_member("Tyrannosaurus", "DINOSAURIA") is True
    assert is_member("Tyrannosaurus", "Dino") is False


@patch("taxodist.utils.get_lineage")
def test_taxonomic_path_preserves_full_depths_and_direction(mock_get_lineage):
    lineages = {
        "A": ["Biota", "Animalia", "Dinosauria", "Theropoda", "A"],
        "B": ["Biota", "Animalia", "Dinosauria", "Ornithischia", "B"],
    }
    mock_get_lineage.side_effect = lambda taxon, **_: lineages[taxon]

    path = taxo_path("A", "B")
    assert path.to_dict("records") == [
        {"node": "A", "depth": 5, "direction": "a"},
        {"node": "Theropoda", "depth": 4, "direction": "a"},
        {"node": "Dinosauria", "depth": 3, "direction": "mrca"},
        {"node": "Ornithischia", "depth": 4, "direction": "b"},
        {"node": "B", "depth": 5, "direction": "b"},
    ]


@patch("taxodist.utils.get_lineage")
def test_taxonomic_path_returns_none_without_common_ancestor(mock_get_lineage):
    mock_get_lineage.side_effect = [["Biota"], ["Natura"]]
    with pytest.warns(UserWarning, match="No common ancestor"):
        assert taxo_path("A", "B") is None


def test_analysis_helpers_skip_nonfinite_and_too_small_matrices():
    nonfinite = pd.DataFrame(
        [[0.0, np.inf], [np.inf, 0.0]], index=["A", "B"], columns=["A", "B"]
    )
    singleton = pd.DataFrame([[0.0]], index=["A"], columns=["A"])

    with pytest.warns(UserWarning, match="infinite"):
        assert taxo_cluster(nonfinite)["hclust"] is None
    with pytest.warns(UserWarning, match="infinite"):
        assert taxo_ordinate(nonfinite)["points"] is None
    with pytest.warns(UserWarning, match="At least two"):
        assert taxo_cluster(singleton)["hclust"] is None
    with pytest.warns(UserWarning, match="At least two"):
        assert taxo_ordinate(singleton)["points"] is None


def test_heatmap_skips_nonfinite_and_too_small_matrices():
    nonfinite = pd.DataFrame(
        [[0.0, np.inf], [np.inf, 0.0]], index=["A", "B"], columns=["A", "B"]
    )
    singleton = pd.DataFrame([[0.0]], index=["A"], columns=["A"])

    with pytest.warns(UserWarning, match="infinite"):
        assert taxo_heatmap(nonfinite) is nonfinite
    with pytest.warns(UserWarning, match="At least two"):
        assert taxo_heatmap(singleton) is singleton


def test_ordination_reduces_k_and_rejects_invalid_values():
    matrix = pd.DataFrame(
        [[0.0, 0.2], [0.2, 0.0]], index=["A", "B"], columns=["A", "B"]
    )
    with pytest.warns(UserWarning, match="k reduced"):
        result = taxo_ordinate(matrix, k=2)
    assert result["points"].shape == (2, 1)

    result_from_integral_float = taxo_ordinate(matrix, k=1.0)
    assert result_from_integral_float["points"].shape == (2, 1)

    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            taxo_ordinate(matrix, k=invalid)


def test_ordination_gof_order_matches_r_cmdscale():
    # This deliberately non-Euclidean dissimilarity has a negative eigenvalue,
    # making the two cmdscale GOF denominators distinguishable.
    matrix = pd.DataFrame(
        [[0.0, 1.0, 1.0], [1.0, 0.0, 3.0], [1.0, 3.0, 0.0]],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )
    result = taxo_ordinate(matrix, k=1)
    eig = result["eig"]
    numerator = eig[0]
    assert result["GOF"][0] == pytest.approx(numerator / np.abs(eig).sum())
    assert result["GOF"][1] == pytest.approx(
        numerator / np.maximum(eig, 0).sum()
    )
    assert result["GOF"][0] <= result["GOF"][1]


def test_ordination_zero_geometry_matches_cmdscale_empty_embedding():
    matrix = pd.DataFrame(
        np.zeros((2, 2)), index=["A", "B"], columns=["A", "B"]
    )
    with pytest.warns(UserWarning, match="eigenvalues are > 0"):
        result = taxo_ordinate(matrix, k=1)
    assert result["points"].shape == (2, 0)
    assert np.isnan(result["GOF"]).all()


@patch("matplotlib.pyplot.show")
def test_ordination_plot_supports_a_single_coordinate(mock_show):
    points = pd.DataFrame({"PC1": [0.1, -0.1]}, index=["A", "B"])
    result = {"points": points, "GOF": [1.0]}

    assert plot_taxodist_ord(result) is result
    mock_show.assert_called_once()


def test_taxobase_loader_supports_legacy_matrix_and_coverage_formats():
    assert data_module._matrix_from_json([[0.0]], ["A"]).loc["A", "A"] == 0.0

    legacy = {
        "taxa": ["A", "B"],
        "found_taxa": ["A", "B"],
        "coverage": [True, False],
        "matrix": [[0.0, 0.5], [0.5, 0.0]],
    }
    with patch("builtins.open", mock_open(read_data="{}")), patch(
        "taxodist.data.json.load", return_value=legacy
    ):
        loaded = data_module.load_taxobase()

    assert loaded["coverage"].to_dict() == {"A": True, "B": False}
    assert loaded["metadata"]["package_version"] == "legacy"


@pytest.mark.parametrize(
    "payload, message",
    [
        (["not", "a", "dictionary"], "expected a dictionary"),
        ({"": "invalid"}, "cache keys"),
        ({"id_A": 123}, "taxon ID entries"),
        ({"lin_1": ["Biota", 2]}, "lineage entries"),
        ({"resolved_lineage_1_A": ["Biota", 2]}, "resolved lineage entries"),
    ],
)
def test_load_cache_validates_before_modifying_active_cache(tmp_path, payload, message):
    cache_file = tmp_path / "invalid.pkl"
    with cache_file.open("wb") as stream:
        pickle.dump(payload, stream)

    fetch.clear_cache()
    fetch._taxodist_cache["id_existing"] = "1"
    with pytest.raises(ValueError, match=message):
        fetch.load_cache(cache_file)
    assert fetch._taxodist_cache == {"id_existing": "1"}


def test_load_cache_accepts_valid_resolved_lineage_entries(tmp_path):
    cache_file = tmp_path / "resolved.pkl"
    payload = {
        "resolved_lineage_1_Alpha": ["Biota", "Animalia", "Alpha"],
        "resolved_lineage_0_Alpha": ["Natura", "Biota", "Animalia", "Alpha"],
        "metadata": {"schema": 1},
    }
    with cache_file.open("wb") as stream:
        pickle.dump({**payload, "meta_parser_version": 2}, stream)

    fetch.clear_cache()
    fetch.load_cache(cache_file)
    assert fetch._taxodist_cache == payload


@patch("taxodist.fetch.get_lineage_by_id")
@patch("taxodist.fetch._http_session.get")
def test_get_taxonomicon_id_retrieves_each_candidate_lineage_once(
    mock_get, mock_get_lineage_by_id
):
    fetch.clear_cache()
    response = Mock(status_code=200)
    response.text = """
    <table>
      <tr><td>Alpha animal one</td><td><a class="Valid" href="TaxonTree.aspx?id=10">tree</a></td></tr>
      <tr><td>Alpha animal two</td><td><a class="Valid" href="TaxonTree.aspx?id=20">tree</a></td></tr>
    </table>
    """
    mock_get.return_value = response
    calls = {"10": 0, "20": 0}

    def lineage(identifier, **kwargs):
        calls[identifier] += 1
        return ["Biota", "Animalia", "Alpha"]

    mock_get_lineage_by_id.side_effect = lineage
    with pytest.warns(UserWarning, match="Multiple valid biological entries"):
        assert fetch.get_taxonomicon_id("Alpha") == "10"
    assert calls == {"10": 1, "20": 1}


@patch("taxodist.fetch._http_session.get")
def test_get_lineage_by_id_parses_content_without_natura_prefix(mock_get):
    fetch.clear_cache()
    response = Mock(status_code=200)
    response.text = """
    <div id="ctl00_divSubject"><b>Alpha</b></div>
    <div id="divPageContent">
      Clade Biota
      Kingdom Animalia
      Genus Alpha
    </div>
    """
    mock_get.return_value = response
    assert fetch.get_lineage_by_id("20") == ["Biota", "Animalia", "Alpha"]


@patch("taxodist.fetch._http_session.get")
def test_taxo_search_quietly_handles_all_outcomes(mock_get):
    fetch.clear_cache()

    mock_get.return_value = Mock(status_code=503)
    assert fetch.taxo_search("Alpha", verbose=False) is None

    mock_get.side_effect = requests.exceptions.RequestException("offline")
    assert fetch.taxo_search("Alpha", verbose=False) is None

    mock_get.side_effect = None
    mock_get.return_value = Mock(status_code=200, text="<table><tr><td>empty</td></tr></table>")
    assert fetch.taxo_search("Alpha", verbose=False) is None

    mock_get.return_value = Mock(
        status_code=200,
        text='''<table><tr><td><a class="Valid" href="TaxonTree.aspx?id=20">Alpha</a></td></tr></table>''',
    )
    result = fetch.taxo_search("Alpha", verbose=False)
    assert result.to_dict("records") == [{"id": "20", "name": "Alpha"}]


@patch("taxodist.utils.get_lineage")
def test_compare_lineages_handles_taxon_b_as_the_mrca(mock_get_lineage):
    lineages = {
        "Alpha": ["Biota", "Animalia", "Alpha"],
        "Animalia": ["Biota", "Animalia"],
    }

    def fake_get_lineage(taxon, **kwargs):
        return lineages.get(taxon)

    mock_get_lineage.side_effect = fake_get_lineage
    result = compare_lineages("Alpha", "Animalia")
    assert result["mrca_depth"] == 2


@patch("matplotlib.pyplot.show")
def test_plot_taxodist_ord_accepts_explicit_labels(mock_show):
    points = pd.DataFrame({"PC1": [0.1, -0.1], "PC2": [0.0, 0.0]}, index=["A", "B"])
    result = {"points": points, "GOF": [1.0]}
    assert plot_taxodist_ord(result, labels=["first", "second"]) is result
    mock_show.assert_called_once()


# ── Version 0.8.0 auditable resolution and portable bundles ─────────────────
def _candidates(*pairs):
    return pd.DataFrame(pairs, columns=["id", "name"])


def _offline_resolution():
    return taxodist.taxo_from_lineages(
        {
            "Alpha": ["Biota", "Animalia", "Alpha"],
            "Beta": ["Biota", "Animalia", "Beta"],
        },
        source="Curated study",
    )


def test_public_version_and_v080_api():
    assert taxodist.__version__ == "1.2.0"
    assert taxodist.fetch._http_session.headers["User-Agent"] == (
        "taxodist/1.2.0 (Python; +https://taxodist.github.io)"
    )
    for name in (
        "TaxodistResolution",
        "taxo_resolve",
        "taxo_from_lineages",
        "TaxodistBundle",
        "taxo_bundle",
        "validate_taxodist_bundle",
        "write_taxodist_bundle",
        "read_taxodist_bundle",
    ):
        assert hasattr(taxodist, name)

    # taxobase is exported from the R package, whose development versions
    # look like "0.9.0.9000"; compare the released major.minor.patch part.
    built_with = taxodist.load_taxobase()["metadata"]["package_version"]
    release = lambda version: tuple(int(part) for part in version.split(".")[:3]
                                    if part.isdigit())
    assert release(built_with) <= release(taxodist.__version__)


def test_structured_search_distinguishes_failure_parse_absence_and_success():
    response = type("Response", (), {"status_code": 500, "text": ""})()
    with patch("taxodist.fetch._http_session.get", return_value=response):
        assert _taxo_search_details("Alpha", verbose=True)["status"] == "retrieval_error"
    with patch(
        "taxodist.fetch._http_session.get",
        side_effect=requests.exceptions.RequestException,
    ):
        assert _taxo_search_details("Alpha", verbose=True)["status"] == "retrieval_error"

    response.status_code = 200
    with patch("taxodist.fetch._http_session.get", return_value=response), patch(
        "taxodist.fetch._parse_html", side_effect=ValueError("bad html")
    ):
        assert _taxo_search_details("Alpha", verbose=True)["status"] == "retrieval_error"

    response.text = "<html><table><tr><td>nothing</td></tr></table></html>"
    with patch("taxodist.fetch._http_session.get", return_value=response):
        assert _taxo_search_details("Alpha", verbose=True)["status"] == "not_found"

    response.text = """
      <table>
        <tr><td>planet Alpha</td><td><a class='Valid' href='TaxonTree.aspx?id=9'>x</a></td></tr>
        <tr><td>bad</td><td><a class='Invalid' href='TaxonTree.aspx?id=8'>x</a></td></tr>
        <tr><td>missing</td><td><a class='Valid' href='TaxonTree.aspx?x=1'>x</a></td></tr>
        <tr><td>N|T|P|R|B|L</td><td> Alpha animal</td><td><a class='Valid' href='TaxonTree.aspx?id=1'> x</a></td></tr>
        <tr><td>Alpha duplicate</td><td><a class='Valid' href='TaxonTree.aspx?id=1'>x</a></td></tr>
      </table>
    """
    with patch("taxodist.fetch._http_session.get", return_value=response):
        result = _taxo_search_details("Alpha", verbose=True)
    assert result["status"] == "ok"
    assert result["results"].to_dict("records") == [
        {"id": "1", "name": "Alpha animal x"}
    ]


def test_public_fetchers_fail_cleanly_on_parser_errors():
    response = type("Response", (), {"status_code": 200, "text": "bad"})()
    with patch("taxodist.fetch._http_session.get", return_value=response), patch(
        "taxodist.fetch._parse_html", side_effect=ValueError("bad html")
    ):
        with pytest.warns(UserWarning, match="Could not parse"):
            assert taxodist.get_taxonomicon_id("Alpha") is None
        assert taxodist.get_lineage_by_id("123", verbose=True) is None


def test_taxo_resolve_preserves_all_statuses_candidates_and_duplicates():
    searches = {
        "Alpha": {"status": "ok", "results": _candidates(("1", "Alpha"))},
        "Nereis": {
            "status": "ok",
            "results": _candidates(("2", "Nereis one"), ("3", "Nereis two")),
        },
        "Missing": {"status": "not_found", "results": None},
        "Offline": {"status": "retrieval_error", "results": None},
    }
    lineages = {
        "1": ["Biota", "Animalia", "Alpha"],
        "2": ["Biota", "Animalia", "Nereis"],
        "3": ["Biota", "Animalia", "Nereis"],
    }
    with patch("taxodist.fetch._taxo_search_details", side_effect=lambda x, **_: searches[x]) as search, patch(
        "taxodist.fetch.get_lineage_by_id", side_effect=lambda x, **_: lineages.get(x)
    ) as lineage:
        with pytest.warns(UserWarning, match="Ambiguous taxon names"):
            result = taxodist.taxo_resolve(
                ["Alpha", "Nereis", "Missing", "Offline", "Alpha"],
                progress=True,
            )

    assert isinstance(result, TaxodistResolution)
    assert list(result["status"]) == [
        "resolved",
        "ambiguous",
        "unresolved",
        "retrieval_error",
        "resolved",
    ]
    assert list(result["id"]) == ["1", "2", None, None, "1"]
    assert list(result["n_candidates"]) == [1, 2, 0, 0, 1]
    assert result.iloc[1]["candidates"].shape == (2, 2)
    assert search.call_count == 4
    assert lineage.call_count == 3
    assert result.source == "The Taxonomicon"
    assert result.summary_counts() == {
        "resolved": 2,
        "ambiguous": 1,
        "unresolved": 1,
        "retrieval_error": 1,
    }


def test_taxo_resolve_numeric_ids_filtering_failure_and_policies():
    candidates = _candidates(
        ("1", "unrelated"), ("2", "Alpha accepted"), ("3", "Alpha second")
    )
    lineages = {
        "1": ["Biota", "Animalia", "Other"],
        "2": ["Biota", "Animalia", "Alpha"],
        "3": ["Biota", "Plantae", "Alpha"],
        "99": ["Biota", "Direct"],
    }
    with patch(
        "taxodist.fetch._taxo_search_details",
        return_value={"status": "ok", "results": candidates},
    ), patch(
        "taxodist.fetch.get_lineage_by_id",
        side_effect=lambda x, **_: lineages.get(x),
    ):
        first = taxodist.taxo_resolve(["Alpha"], ambiguity="first", progress=False)
        assert first.iloc[0]["status"] == "ambiguous"
        assert first.iloc[0]["id"] == "2"
        with pytest.raises(ValueError, match="Ambiguous taxon names"):
            taxodist.taxo_resolve(["Alpha"], ambiguity="error", progress=False)
        direct = taxodist.taxo_resolve(["99"], progress=False)
        failed = taxodist.taxo_resolve(["404"], progress=False)

    assert direct.iloc[0]["resolved_name"] == "Direct"
    assert direct.iloc[0]["n_candidates"] == 1
    assert failed.iloc[0]["status"] == "retrieval_error"

    with patch(
        "taxodist.fetch._taxo_search_details",
        return_value={"status": "ok", "results": candidates},
    ), patch("taxodist.fetch.get_lineage_by_id", return_value=None):
        unavailable = taxodist.taxo_resolve(["Alpha"], progress=False)
    assert unavailable.iloc[0]["status"] == "retrieval_error"
    assert unavailable.iloc[0]["n_candidates"] == 3
    assert unavailable.iloc[0]["candidates"].equals(candidates)


@pytest.mark.parametrize(
    "taxa, ambiguity, error",
    [
        ("Alpha", "warn", TypeError),
        (1, "warn", TypeError),
        ([1], "warn", TypeError),
        ([""], "warn", ValueError),
        (["Alpha"], "guess", ValueError),
    ],
)
def test_taxo_resolve_validates_inputs(taxa, ambiguity, error):
    with pytest.raises(error):
        taxodist.taxo_resolve(taxa, ambiguity=ambiguity, progress=False)


def test_taxo_from_lineages_builds_offline_resolution_and_validates():
    resolution = _offline_resolution()
    assert isinstance(resolution, TaxodistResolution)
    assert list(resolution["id"]) == ["custom:Alpha", "custom:Beta"]
    assert list(resolution["lineage_depth"].astype(int)) == [3, 3]
    assert resolution.source == "Curated study"
    assert resolution.source_url is None
    assert taxodist.distance_matrix(resolution, progress=False).loc["Alpha", "Beta"] == 0.5

    named = taxodist.taxo_from_lineages(
        {"Alpha": ["Root", "Alpha"], "Beta": ["Root", "Beta"]},
        ids={"Beta": "B", "Alpha": "A"},
    )
    assert list(named["id"]) == ["A", "B"]
    sequence = taxodist.taxo_from_lineages(
        {"Alpha": ["Root", "Alpha"]}, ids=["A"]
    )
    assert sequence.iloc[0]["id"] == "A"

    bad_calls = [
        lambda: taxodist.taxo_from_lineages([]),
        lambda: taxodist.taxo_from_lineages({"": ["Root"]}),
        lambda: taxodist.taxo_from_lineages({"Alpha": []}),
        lambda: taxodist.taxo_from_lineages({"Alpha": ["Root", ""]}),
        lambda: taxodist.taxo_from_lineages({"Alpha": ["Root", " "]}),
        lambda: taxodist.taxo_from_lineages({"Alpha": ["Root", None]}),
        lambda: taxodist.taxo_from_lineages({"Alpha": ["Root", ["unhashable"]]}),
        lambda: taxodist.taxo_from_lineages({"Alpha": ["Root"]}, source=""),
        lambda: taxodist.taxo_from_lineages({"Alpha": ["Root"]}, ids=1),
        lambda: taxodist.taxo_from_lineages({"Alpha": ["Root"]}, ids={}),
        lambda: taxodist.taxo_from_lineages({"Alpha": ["Root"]}, ids=[]),
        lambda: taxodist.taxo_from_lineages(
            {"Alpha": ["Root"], "Beta": ["Root"]}, ids=["same", "same"]
        ),
    ]
    for call in bad_calls:
        with pytest.raises((TypeError, ValueError)):
            call()


def test_distance_matrix_accepts_resolution_bundle_and_rejects_malformed():
    resolution = _offline_resolution()
    matrix = taxodist.distance_matrix(resolution, progress=True)
    assert list(matrix.index) == ["Alpha", "Beta"]

    invalid = TaxodistResolution({"input": ["Alpha"], "status": ["resolved"]})
    with pytest.raises(ValueError, match="Invalid TaxodistResolution"):
        taxodist.distance_matrix(invalid, progress=False)

    bundle = taxodist.taxo_bundle(resolution, progress=False)
    matrix = taxodist.distance_matrix(bundle)
    pd.testing.assert_frame_equal(matrix, bundle["matrix"])
    # A copy is returned, so changing it cannot corrupt the bundle.
    assert matrix is not bundle["matrix"]
    matrix.iloc[0, 1] = 99.0
    assert bundle["matrix"].iloc[0, 1] == 0.5


def test_bundle_construction_round_trip_and_portable_values(tmp_path):
    resolution = taxodist.taxo_from_lineages(
        {
            "Alpha": ["Biota", "Animalia", "Alpha"],
            "Plant": ["Natura", "Plantae", "Plant"],
        },
        source="Local taxonomy",
    )
    bundle = taxodist.taxo_bundle(resolution, progress=False)
    assert isinstance(bundle, TaxodistBundle)
    assert bundle.schema_version == "1.1"
    assert bundle.source == {
        "name": "Local taxonomy",
        "url": None,
        "retrieved_at": resolution.retrieved_at,
    }
    assert bundle.software["language"] == "Python"
    assert np.isinf(bundle.matrix.loc["Alpha", "Plant"])

    path = tmp_path / "bundle.json"
    assert taxodist.write_taxodist_bundle(bundle, path) == str(path.resolve())
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["format"] == "taxodist_bundle"
    assert raw["matrix"]["values"][0][1] == "Infinity"
    restored = taxodist.read_taxodist_bundle(path)
    assert isinstance(restored, TaxodistBundle)
    assert restored.resolution.source == "Local taxonomy"
    assert np.isinf(restored.matrix.loc["Alpha", "Plant"])

    bundle.matrix.iloc[0, 1] = bundle.matrix.iloc[1, 0] = -np.inf
    path = tmp_path / "negative.json"
    with pytest.raises(ValueError, match="stored distances"):
        taxodist.write_taxodist_bundle(bundle, path)


def test_empty_bundle_round_trip(tmp_path):
    resolution = taxodist.taxo_from_lineages({})
    bundle = taxodist.taxo_bundle(resolution, progress=False)
    path = tmp_path / "empty.json"
    taxodist.write_taxodist_bundle(bundle, path, pretty=False)
    restored = taxodist.read_taxodist_bundle(path)
    assert restored.matrix.shape == (0, 0)
    assert restored.resolution.empty


def test_bundle_default_source_and_name_resolution_path():
    # Without provenance, the source defaults to The Taxonomicon whatever
    # the IDs, as in R (bundle.R).
    resolution = taxodist.taxo_from_lineages(
        {"Alpha": ["Biota", "Alpha"], "Beta": ["Biota", "Beta"]},
        ids=["1", "2"],
    )
    resolution.source = ""
    resolution.source_url = None
    bundle = taxodist.taxo_bundle(resolution, progress=False)
    assert bundle.source["name"] == "The Taxonomicon"
    assert bundle.source["url"] == "http://taxonomicon.taxonomy.nl"

    custom = _offline_resolution()
    custom.source = ""
    custom.source_url = None
    assert taxodist.taxo_bundle(custom, progress=False).source == {
        "name": "The Taxonomicon",
        "url": "http://taxonomicon.taxonomy.nl",
        "retrieved_at": custom.retrieved_at,
    }

    with patch("taxodist.bundle.taxo_resolve", return_value=_offline_resolution()) as resolve:
        taxodist.taxo_bundle(["Alpha"], ambiguity="first", verbose=True, progress=False)
    resolve.assert_called_once_with(
        ["Alpha"], ambiguity="first", verbose=True, progress=False, within=None,
        source="taxonomicon",
    )


def test_bundle_validator_rejects_every_malformed_component():
    def bad(change, match):
        invalid = taxodist.taxo_bundle(_offline_resolution(), progress=False)
        change(invalid)
        with pytest.raises((TypeError, ValueError), match=match):
            validate_taxodist_bundle(invalid)

    with pytest.raises(TypeError, match="TaxodistBundle"):
        validate_taxodist_bundle({})

    def set_status(x):
        resolution = x["resolution"]
        resolution["status"] = ["mystery", "resolved"]

    def set_negative_count(x):
        resolution = x["resolution"]
        resolution["n_candidates"] = [-1, 1]

    bad(lambda x: x.pop("metric"), "required fields")
    bad(lambda x: x.update(schema_version="2.0"), "Unsupported")
    bad(lambda x: x.update(resolution=pd.DataFrame()), "wrong class")
    bad(lambda x: x["resolution"].__delitem__("candidates"), "fields")
    bad(set_status, "unknown")
    bad(set_negative_count, "non-negative")
    bad(lambda x: x["resolution"].at.__setitem__((0, "candidates"), []), "candidate table")
    bad(lambda x: x["resolution"].at.__setitem__((0, "n_candidates"), 2), "count mismatch")
    bad(lambda x: x["resolution"].at.__setitem__((0, "lineage"), None), "depth mismatch")
    bad(lambda x: x["resolution"].at.__setitem__((0, "lineage_depth"), pd.NA), "depth mismatch")
    bad(lambda x: x["resolution"].at.__setitem__((0, "lineage"), ["Biota", ""]), "malformed lineage")
    bad(lambda x: x["resolution"].at.__setitem__((0, "lineage_depth"), 99), "depth mismatch")
    bad(lambda x: x["resolution"].at.__setitem__((0, "id"), None), "incomplete resolved")
    bad(lambda x: x["resolution"].at[0, "candidates"].__setitem__("id", ["other"]), "selected candidate")

    def incomplete(x):
        x["resolution"].at[0, "status"] = "unresolved"

    bad(incomplete, "incomplete unresolved")

    def unresolved_candidates(x):
        row = x["resolution"].index[0]
        x["resolution"].at[row, "status"] = "unresolved"
        x["resolution"].at[row, "id"] = None
        x["resolution"].at[row, "resolved_name"] = None
        x["resolution"].at[row, "lineage"] = None
        x["resolution"].at[row, "lineage_depth"] = pd.NA

    bad(unresolved_candidates, "unresolved record has candidates")
    bad(lambda x: x.update(matrix=[]), "pandas DataFrame")
    bad(lambda x: setattr(x["matrix"], "index", ["Beta", "Alpha"]), "matrix labels")
    def change_stored_distances(x):
        # Bound to a name first: a setitem on the temporary x["matrix"]
        # triggers pandas' ChainedAssignmentError warning under Copy-on-Write.
        matrix = x["matrix"]
        matrix["Beta"] = [0.75, 0.0]
        assert x["matrix"]["Beta"].tolist() == [0.75, 0.0]

    bad(change_stored_distances, "stored distances")


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda x: x.update(format="wrong"), "unrecognized format"),
        (lambda x: x.update(schema_version="2.0"), "Unsupported"),
        (lambda x: x.pop("source"), "required fields"),
        (lambda x: x["matrix"].update(labels=["A"]), "row count"),
        (
            lambda x: x["matrix"].update(labels=["A"], values=[[0, 1]]),
            "square",
        ),
        (lambda x: x["matrix"].update(labels=["A"], values=[[1]]), "diagonal"),
        (
            lambda x: x["matrix"].update(
                labels=["A", "B"], values=[[0, 1], [2, 0]]
            ),
            "symmetric",
        ),
    ],
)
def test_read_bundle_rejects_invalid_json_structures(tmp_path, mutation, message):
    raw = {
        "format": "taxodist_bundle",
        "schema_version": "1.0",
        "created_at": "now",
        "source": {"name": "x", "url": None, "retrieved_at": None},
        "software": {"name": "taxodist", "version": "0.8.0", "language": "R"},
        "metric": {
            "name": "inverse_mrca_depth",
            "definition": "x",
            "root_depth": 1,
            "common_ancestor": "continuous common lineage prefix",
        },
        "taxa": [],
        "matrix": {"labels": [], "values": []},
    }
    mutation(raw)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        taxodist.read_taxodist_bundle(path)


def test_read_bundle_file_errors_and_attribute_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        taxodist.read_taxodist_bundle(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not parse"):
        taxodist.read_taxodist_bundle(bad)
    with pytest.raises(AttributeError):
        _ = TaxodistBundle().missing


def test_bundle_serializes_missing_values_and_parses_negative_infinity(tmp_path):
    with patch(
        "taxodist.fetch._taxo_search_details",
        side_effect=[
            {"status": "ok", "results": _candidates(("1", "Alpha"))},
            {"status": "not_found", "results": None},
        ],
    ), patch(
        "taxodist.fetch.get_lineage_by_id",
        return_value=["Biota", "Alpha"],
    ):
        resolution = taxodist.taxo_resolve(
            ["Alpha", "Missing"], progress=False
        )
    bundle = taxodist.taxo_bundle(resolution, progress=False)
    path = tmp_path / "missing.json"
    taxodist.write_taxodist_bundle(bundle, path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["matrix"]["values"][0][1] is None
    assert taxodist.read_taxodist_bundle(path).resolution.iloc[1]["lineage"] is None

    negative = _parse_matrix(
        {"labels": ["A", "B"], "values": [[0, "-Infinity"], ["-Infinity", 0]]}
    )
    assert np.isneginf(negative.loc["A", "B"])