"""
Live integration tests: every source is asked for a few well-known taxa and the
answers are checked for structure, not for exact content (classifications
change). They need network access and are skipped unless the environment
variable TAXODIST_LIVE_TESTS is set (for example ``TAXODIST_LIVE_TESTS=1``).
Restrict them to some sources with ``TAXODIST_LIVE_SOURCES=gbif,worms``, or
select them with ``pytest -m live``.

Mirrors tests/testthat/test-live.R of the R package.
"""

import math
import os

import pytest

import taxodist
import taxodist.fetch as fetch
import taxodist.sources as sources

ENABLED = bool(os.environ.get("TAXODIST_LIVE_TESTS"))

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not ENABLED, reason="set TAXODIST_LIVE_TESTS=1 to run the live tests"),
]


def live_sources():
    selected = os.environ.get("TAXODIST_LIVE_SOURCES", "")
    if selected.strip():
        return [s.strip() for s in selected.split(",") if s.strip()]
    return [s for s in sources._SOURCE_IDS if s != "taxonomicon"]


# One taxon that every source of the family should know.
LIVE_NAMES = {
    "ott": "Homo sapiens", "ncbi": "Homo sapiens", "gbif": "Homo sapiens",
    "col": "Homo sapiens", "worms": "Delphinus delphis", "itis": "Homo sapiens",
    "inat": "Homo sapiens", "pbdb": "Tyrannosaurus", "gtdb": "Escherichia coli",
    "irmng": "Tyrannosaurus", "bold": "Homo sapiens", "wikidata": "Homo sapiens",
}

PAIRS = {
    "ott": ("Homo", "Pan"), "ncbi": ("Homo", "Pan"), "gbif": ("Homo", "Pan"),
    "col": ("Homo", "Pan"), "worms": ("Delphinus", "Orcinus"), "itis": ("Homo", "Pan"),
    "inat": ("Homo", "Pan"), "pbdb": ("Tyrannosaurus", "Triceratops"),
    "gtdb": ("Escherichia", "Bacillus"), "irmng": ("Homo", "Pan"),
    "bold": ("Homo", "Pan"), "wikidata": ("Homo", "Pan"),
}

SOURCES = live_sources() if ENABLED else []
if not ENABLED:
    # One skipped test per test function is enough when the tests are off.
    SOURCES = [None]


@pytest.mark.parametrize("source", SOURCES)
def test_every_source_resolves_a_well_known_taxon_with_a_coherent_lineage(source):
    fetch.clear_cache()
    name = LIVE_NAMES[source]
    res = taxodist.taxo_resolve([name], source=source, progress=False, ambiguity="first")
    assert res["status"][0] in ("resolved", "ambiguous"), f"{source} {name}"
    lineage = res["lineage"][0]
    ranks = res["ranks"][0]
    assert len(lineage) >= 4
    assert len(ranks) == len(lineage)
    assert all(isinstance(node, str) for node in lineage)
    assert len(set(lineage)) == len(lineage)
    assert res["id"][0].startswith(f"{source}:")
    assert lineage[-1].lower() == name.lower()
    # The same taxon is found again by its identifier.
    again = taxodist.taxo_resolve([res["id"][0]], source=source, progress=False)
    assert again["lineage"][0] == lineage
    assert res.source_url


@pytest.mark.parametrize("source", SOURCES)
def test_two_taxa_of_a_source_are_at_a_finite_distance(source):
    fetch.clear_cache()
    res = taxodist.taxo_resolve(
        list(PAIRS[source]), source=source, progress=False, ambiguity="first"
    )
    assert all(status in ("resolved", "ambiguous") for status in res["status"])
    d = taxodist.distance_matrix(res)
    assert math.isfinite(float(d.iloc[0, 1]))


@pytest.mark.parametrize("source", SOURCES)
def test_an_invented_name_is_unresolved_not_an_error_in_every_source(source):
    fetch.clear_cache()
    res = taxodist.taxo_resolve(["Fakeosaurus inventus"], source=source, progress=False)
    assert list(res["status"]) == ["unresolved"]
