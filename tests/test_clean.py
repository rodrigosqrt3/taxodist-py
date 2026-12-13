"""taxo_clean_names(), ported from tests/testthat/test-clean.R."""

import numpy as np
import pandas as pd
import pytest

from taxodist import taxo_clean_names as clean


def test_authorship_years_and_parentheses_are_removed():
    out = clean(["Panthera leo (Linnaeus, 1758)", "Quercus robur L.",
                 "Canis lupus Linnaeus, 1758", "Rosa canina ex Smith in Jones",
                 "Acer (Sect. Acer) campestre"])
    assert list(out["name"]) == ["Panthera leo", "Quercus robur", "Canis lupus",
                                 "Rosa canina", "Acer campestre"]
    assert (out["rank"] == "species").all()
    assert out["changed"].all()
    assert "authorship removed" in out["note"][1]
    assert "parenthesised text removed" in out["note"][0]


def test_open_nomenclature_and_bare_genera_give_the_genus():
    out = clean(["Carex sp.", "Carex spp.", "Carex sp.1", "Carex indet.", "Carex",
                 "Carex Linnaeus"])
    assert list(out["name"]) == ["Carex"] * 6
    assert (out["rank"] == "genus").all()
    assert "open nomenclature" in out["note"][0]
    assert "genus only" in out["note"][4]
    assert list(out["changed"]) == [True, True, True, True, False, True]
    assert out["note"][4] == "genus only"


def test_qualifiers_hybrid_signs_underscores_and_case_are_handled():
    out = clean(["Rana cf. temporaria", "Rana aff temporaria", "Rana temporaria?",
                 "Mentha x piperita", "Mentha × piperita",
                 "×Triticosecale rimpaui", "homo_sapiens",
                 "  PANTHERA   LEO  "])
    assert list(out["name"]) == (["Rana temporaria"] * 3 + [
        "Mentha piperita", "Mentha piperita", "Triticosecale rimpaui",
        "Homo sapiens", "Panthera leo"])
    assert "qualifier removed" in out["note"][0]
    assert "hybrid sign removed" in out["note"][3]
    assert "underscores replaced" in out["note"][6]
    assert "case fixed" in out["note"][6]


def test_infraspecific_parts_follow_the_level():
    x = ["Salix alba var. vitellina", "Homo sapiens sapiens",
         "Salix alba subsp. alba (L.) Jones"]
    assert list(clean(x)["name"]) == ["Salix alba", "Homo sapiens", "Salix alba"]
    assert "infraspecific part dropped" in clean(x)["note"][0]
    out = clean(x, level="infraspecific")
    assert list(out["name"]) == ["Salix alba vitellina", "Homo sapiens sapiens",
                                 "Salix alba alba"]
    assert (out["rank"] == "infraspecific").all()
    assert clean("Salix alba", level="infraspecific")["rank"][0] == "species"
    genus = clean(["Salix alba", "Salix sp."], level="genus")
    assert list(genus["name"]) == ["Salix", "Salix"]
    assert "reduced to the genus" in genus["note"][0]


def test_empty_and_unusable_names_give_na():
    out = clean([None, "", "   ", "123", "()", "x", "cf."])
    assert list(out["name"]) == [None] * 7
    assert list(out["note"][:5]) == ["empty", "empty", "empty", "no genus", "no genus"]
    assert out["note"][6] == "qualifier removed; no genus"
    assert not out["changed"][0]
    assert out["rank"][0] is None
    assert len(clean([])["name"]) == 0
    assert list(clean([]).columns) == ["input", "name", "rank", "changed", "note"]
    with pytest.raises(TypeError, match="character vector"):
        clean(1)
    with pytest.raises(TypeError, match="character vector"):
        clean([1, "a"])
    with pytest.raises(ValueError, match="should be one of"):
        clean("a", level="family")


def test_a_clean_name_is_returned_unchanged():
    out = clean(["Homo sapiens", "Pan"])
    assert not out["changed"].any()
    assert list(out["note"]) == ["", "genus only"]


def test_trailing_commas_and_a_leading_hybrid_sign_are_handled():
    out = clean(["Canis lupus, Linnaeus 1758", "× Festulolium", "×Festulolium"])
    assert list(out["name"]) == ["Canis lupus", "Festulolium", "Festulolium"]
    assert list(out["note"][1:]) == ["hybrid sign removed; genus only"] * 2
    assert clean("; ,")["note"][0] == "empty"


def test_odd_spaces_leading_brackets_and_lone_markers_are_handled():
    out = clean(["Aus bus", "Aus bus L.", " ", "Aus bus", "(Aus) bus",
                 "[Aus] bus", "x", "sp.", "Aus X bus", "Aus bus X cus"])
    assert list(out["name"]) == ["Aus bus", "Aus bus", None, "Aus bus", None, None,
                                 None, None, "Aus bus", "Aus bus"]
    assert out["note"][2] == "empty"
    assert out["note"][4] == "no genus"
    assert "hybrid sign removed" in out["note"][8]
    # The capital of the genus is applied only when it stays one character.
    assert clean("ßa bus")["name"][0] == "ßa bus"


def test_markup_abbreviated_genera_capitalised_epithets_and_a_leading_x_are_handled():
    out = clean(["*Homo sapiens*", "H. sapiens", "H sapiens", "Homo Sapiens",
                 "x Festulolium", "X Festulolium"])
    assert list(out["name"]) == ["Homo sapiens", None, None, "Homo",
                                 "Festulolium", "Festulolium"]
    assert out["note"][0] == "markup removed"
    assert out["note"][1] == "abbreviated genus"
    assert "authorship removed" in out["note"][3]
    assert "hybrid sign removed" in out["note"][4]
    assert out["rank"][0] == "species"
    assert out["rank"][1] is None


def test_python_inputs_nan_series_and_scalar():
    out = clean(pd.Series(["Homo sapiens", np.nan, pd.NA]))
    assert list(out["note"]) == ["", "empty", "empty"]
    assert list(out["changed"]) == [False, False, False]
    assert clean("Homo sapiens")["name"][0] == "Homo sapiens"
    out = clean(["Abies alba var.", "Carex Linné", "Érable rouge"])
    assert list(out["name"]) == ["Abies alba", "Carex", "Érable rouge"]
