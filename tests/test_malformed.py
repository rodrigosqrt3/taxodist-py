"""
Responses of an unexpected shape are failed requests: the candidates and
lineage functions of every source return None (status "retrieval_error") and
never raise. A missing optional rank is a missing rank (None).
"""
import json
import re

import pytest

import taxodist
from taxodist import fetch, sources


def answer(routes):
    def request(source, method, url, body=None):
        for pattern, payload in routes.items():
            if re.search(pattern, url):
                text = payload if isinstance(payload, str) else json.dumps(payload)
                return {"status": 200, "text": text}
        return {"status": None, "text": None}
    return request


@pytest.fixture
def serve(monkeypatch):
    def install(routes):
        fetch.clear_cache()
        monkeypatch.setattr(sources, "_source_request", answer(routes))
    yield install
    fetch.clear_cache()


GOOD_MATCH = {"name": "Homo", "matches": [{"taxon": {"ott_id": 1, "name": "Homo"}}]}


def _match(**changes):
    match = {"taxon": {"ott_id": 1, "name": "Homo"}}
    match["taxon"].update(changes)
    return {"results": [{"name": "Homo", "matches": [match]}]}


OTT_MATCH = [
    [], {"results": "x"}, {"results": [1]}, {"results": [{"matches": []}]},
    {"results": [{"name": "Homo", "matches": "x"}]},
    {"results": [{"name": "Homo", "matches": [5]}]},
    {"results": [{"name": "Homo", "matches": [{"taxon": 5}]}]},
    {"results": [{"name": "Homo", "matches": [{"taxon": {"name": "Homo"}}]}]},
    {"results": [{"name": "Homo", "matches": [{"taxon": {"ott_id": 1}}]}]},
    _match(ott_id=True), _match(ott_id=[1]), _match(name=""), _match(name=3),
]


@pytest.mark.parametrize("payload", OTT_MATCH)
def test_ott_match_names_malformed(serve, payload):
    serve({"match_names": payload})
    assert sources._ott_match_names(["Homo"]) == {"Homo": None}
    res = taxodist.taxo_resolve(["Homo"], source="ott", progress=False)
    assert res["status"][0] == "retrieval_error"


OTT_LINEAGE = [
    [], {}, {"name": 3}, {"name": "x", "lineage": "bad"},
    {"name": "x", "lineage": [5]}, {"name": "x", "lineage": [{"rank": "genus"}]},
    {"name": "x", "lineage": [{"name": "A", "rank": 5}]}, {"name": "x", "rank": 5},
]


@pytest.mark.parametrize("payload", OTT_LINEAGE)
def test_ott_lineage_malformed(serve, payload):
    serve({"taxon_info": payload})
    assert sources._ott_lineage("ott:1") is None
    res = taxodist.taxo_resolve(["ott:1"], source="ott", progress=False)
    assert res["status"][0] == "retrieval_error"


NCBI_SEARCH = [
    [], {}, {"esearchresult": []}, {"esearchresult": {"idlist": "x"}},
    {"esearchresult": {"idlist": [[1]]}}, {"esearchresult": {"idlist": [True]}},
    {"esearchresult": {"idlist": [" "]}},
]


@pytest.mark.parametrize("payload", NCBI_SEARCH)
def test_ncbi_search_malformed(serve, payload):
    serve({"esearch": payload})
    assert sources._ncbi_search("Homo") is None
    res = taxodist.taxo_resolve(["Homo"], source="ncbi", progress=False)
    assert res["status"][0] == "retrieval_error"


def _taxon(tax_id="1", name="Homo", ancestor="Root"):
    pieces = ["<TaxaSet><Taxon>"]
    if tax_id is not None:
        pieces.append(f"<TaxId>{tax_id}</TaxId>")
    if name is not None:
        pieces.append(f"<ScientificName>{name}</ScientificName>")
    pieces.append("<Rank>genus</Rank><LineageEx><Taxon>")
    if ancestor is not None:
        pieces.append(f"<ScientificName>{ancestor}</ScientificName>")
    pieces.append("</Taxon></LineageEx></Taxon></TaxaSet>")
    return "".join(pieces)


@pytest.mark.parametrize(
    "text",
    ["not xml", "<Other/>", _taxon(tax_id=None), _taxon(name=None),
     _taxon(ancestor=None), _taxon(ancestor="")],
)
def test_ncbi_lineage_malformed(serve, text):
    serve({"efetch": text})
    assert sources._ncbi_lineage("ncbi:1") is None


def test_ncbi_unranked_nodes_are_missing_ranks_not_errors(serve):
    serve({"efetch": _taxon()})
    record = sources._ncbi_lineage("ncbi:1")
    assert record["lineage"] == ["Root", "Homo"]
    assert record["ranks"] == [None, "Genus"]


GBIF_INFO = [
    [], {}, {"canonicalName": 3}, {"canonicalName": " "},
    {"canonicalName": "x", "rank": 5}, {"canonicalName": "x", "acceptedKey": [1]},
]


@pytest.mark.parametrize("payload", GBIF_INFO)
def test_gbif_info_and_lineage_malformed(serve, payload):
    serve({r"/species/1$": payload})
    assert sources._gbif_info("1") is None
    assert sources._gbif_lineage("gbif:1") is None


GBIF_PARENTS = [
    {}, [1], [{"rank": "KINGDOM"}], [{"canonicalName": "A", "rank": 3}],
    [{"canonicalName": ""}],
]


@pytest.mark.parametrize("payload", GBIF_PARENTS)
def test_gbif_parents_malformed(serve, payload):
    serve({r"/species/1$": {"canonicalName": "Homo", "rank": "GENUS"},
           "/parents": payload})
    assert sources._gbif_lineage("gbif:1") is None


GBIF_CANDIDATES = [
    [], {"results": "x"}, {"results": [1]}, {"results": [{}]},
    {"results": [{"key": [1]}]}, {"results": [{"key": 1, "acceptedKey": {}}]},
]


@pytest.mark.parametrize("payload", GBIF_CANDIDATES)
def test_gbif_candidates_malformed(serve, payload):
    serve({r"/species\?": payload})
    assert sources._gbif_candidates("Homo") is None
    res = taxodist.taxo_resolve(["Homo"], source="gbif", progress=False)
    assert res["status"][0] == "retrieval_error"


def _usage(**changes):
    row = {
        "usage": {"id": "A1", "status": "accepted", "name": {"scientificName": "Homo"}},
        "classification": [{"id": "R", "name": "Animalia", "rank": "kingdom"}],
    }
    for key, value in changes.items():
        if key in row["usage"]:
            row["usage"][key] = value
        else:
            row[key] = value
    return {"result": [row]}


def _without(payload, *path):
    node = payload["result"][0]
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]
    return payload


COL_CANDIDATES = [
    [], {"result": "x"}, {"result": [1]}, {"result": [{}]},
    {"result": [{"usage": "x"}]}, _without(_usage(), "classification"),
    _usage(classification={}), _usage(classification=[1]),
    _usage(classification=[{"id": "R"}]),
    _usage(classification=[{"id": "R", "name": "A", "rank": 3}]),
    _without(_usage(), "usage", "id"), _usage(id=[1]),
    _without(_usage(), "usage", "name"),
    _usage(name={"scientificName": 3}), _usage(name={"scientificName": "x", "rank": 4}),
    _usage(status="synonym"),  # synonym without parentId
]


@pytest.mark.parametrize("payload", COL_CANDIDATES)
def test_col_candidates_malformed(serve, payload):
    serve({"nameusage/search": payload})
    assert sources._col_candidates("Homo") is None
    res = taxodist.taxo_resolve(["Homo"], source="col", progress=False)
    assert res["status"][0] == "retrieval_error"


COL_TAXON = [
    [], {}, {"name": "x"}, {"name": {"scientificName": 5}, "status": "accepted"},
    {"id": "A1", "status": "accepted", "name": {"scientificName": "Homo"}, "x": 1},
]


@pytest.mark.parametrize("classification", [{}, [1], [{"id": "R"}], "x"])
def test_col_lineage_malformed_classification(serve, classification):
    taxon = {"id": "A1", "status": "accepted", "name": {"scientificName": "Homo"}}
    serve({"/taxon/A1/classification": classification, "/taxon/A1$": taxon})
    assert sources._col_lineage("col:A1") is None


@pytest.mark.parametrize("taxon", COL_TAXON[:4])
def test_col_lineage_malformed_usage(serve, taxon):
    serve({"/taxon/A1/classification": [], "/taxon/A1$": taxon})
    assert sources._col_lineage("col:A1") is None


WORMS_CANDIDATES = [
    {}, "x", [1], [{}], [{"AphiaID": [1], "scientificname": "x"}],
    [{"AphiaID": 1}], [{"AphiaID": 1, "scientificname": "x", "valid_name": 5}],
    [{"AphiaID": 1, "scientificname": "x", "valid_AphiaID": {}}],
]


@pytest.mark.parametrize("payload", WORMS_CANDIDATES)
def test_worms_candidates_malformed(serve, payload):
    serve({"AphiaRecordsByName": payload})
    assert sources._worms_candidates("Homo") is None
    res = taxodist.taxo_resolve(["Homo"], source="worms", progress=False)
    assert res["status"][0] == "retrieval_error"


WORMS_LINEAGE = [
    [], {}, {"scientificname": 3}, {"scientificname": "A", "child": "x"},
    {"scientificname": "A", "child": {"rank": "Genus"}},
    {"scientificname": "A", "rank": 5},
    {"scientificname": "A", "child": {"scientificname": "B", "rank": []}},
]


@pytest.mark.parametrize("payload", WORMS_LINEAGE)
def test_worms_lineage_malformed(serve, payload):
    serve({"AphiaClassificationByAphiaID": payload})
    assert sources._worms_lineage("worms:1") is None
    res = taxodist.taxo_resolve(["worms:1"], source="worms", progress=False)
    assert res["status"][0] == "retrieval_error"


def test_a_missing_rank_is_a_missing_rank_in_every_source(serve):
    serve({
        "taxon_info": {"name": "Homo", "lineage": [{"name": "life"}]},
        r"/species/1$": {"canonicalName": "Homo"},
        "/parents": [{"canonicalName": "Animalia"}],
        "/taxon/A1/classification": [{"id": "R", "name": "Animalia"}],
        "/taxon/A1$": {"id": "A1", "status": "accepted", "name": {"scientificName": "Homo"}},
        "AphiaClassificationByAphiaID": {
            "scientificname": "Animalia", "child": {"scientificname": "Homo"},
        },
    })
    assert sources._ott_lineage("ott:1") == {"lineage": ["life", "Homo"], "ranks": [None, None]}
    assert sources._gbif_lineage("gbif:1")["ranks"] == [None, None, None]
    assert sources._col_lineage("col:A1")["ranks"] == [None, None, None]
    assert sources._worms_lineage("worms:1")["ranks"] == [None, None]


def test_malformed_about_responses_keep_the_default_labels(serve):
    serve({
        "taxonomy/about": [], r"/dataset/3LR$": {"title": 5, "doi": 7, "version": 1},
        "/dataset/d7dddbf4": {"pubDate": 20},
    })
    assert sources._ott_about()["name"] == "Open Tree Taxonomy"
    assert sources._col_about()["name"] == "Catalogue of Life"
    assert sources._gbif_about()["name"] == "GBIF Backbone Taxonomy"
    serve({r"/dataset/3LR$": {"title": "Catalogue", "version": ["x"], "doi": "10.1/x"}})
    assert sources._col_about() == {
        "name": "Catalogue", "url": "https://doi.org/10.1/x",
    }
    serve({r"/dataset/3LR$": {"title": "Catalogue", "version": 2026}})
    assert sources._col_about()["name"] == "Catalogue 2026"
