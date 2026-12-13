"""
ITIS, iNaturalist, and the Paleobiology Database: behaviour beyond the
recorded resolutions, and malformed answers (failed requests, never errors).
"""
import json
import re

import pytest

import taxodist
from taxodist import fetch, sources


def answer(routes, seen=None):
    def request(source, method, url, body=None):
        if seen is not None:
            seen.append(url)
        for pattern, payload in routes.items():
            if re.search(pattern, url):
                text = payload if isinstance(payload, str) else json.dumps(payload)
                return {"status": 200, "text": text}
        return {"status": None, "text": None}
    return request


@pytest.fixture
def serve(monkeypatch):
    def install(routes, seen=None):
        fetch.clear_cache()
        monkeypatch.setattr(sources, "_source_request", answer(routes, seen))
    yield install
    fetch.clear_cache()


def solr(*docs):
    return {"response": {"numFound": len(docs), "docs": list(docs)}}


PATH = "180092:$Kingdom:Animalia$Phylum:Chordata$Species:Homo sapiens$"


def test_every_source_name_in_taxo_sources_is_the_resolution_source_name():
    table = taxodist.taxo_sources().set_index("id")["name"]
    for source in ("itis", "inat", "pbdb", "gtdb"):
        assert table[source] == sources._source_metadata(source)["name"]


def test_the_requests_follow_the_documented_urls(serve):
    seen = []
    serve({}, seen)
    sources._itis_candidates('Homo "x"')
    sources._itis_lineage("itis:180092")
    sources._inat_candidates("Homo sapiens")
    sources._inat_lineage("inat:43584")
    sources._pbdb_candidates("Homo")
    sources._pbdb_lineage("pbdb:38613")
    assert seen == [
        "https://services.itis.gov/?wt=json&rows=100&fl=tsn%2CnameWInd%2Cusage%2CacceptedTSN"
        "&q=nameWOInd%3A%22Homo%20x%22",
        "https://services.itis.gov/?wt=json&rows=100&fl=tsn%2ChierarchySoFarWRanks&q=tsn%3A180092",
        "https://api.inaturalist.org/v1/taxa/autocomplete?q=Homo%20sapiens&per_page=30&is_active=any",
        "https://api.inaturalist.org/v1/taxa/43584",
        "https://paleobiodb.org/data1.2/taxa/list.json?name=Homo&rel=exact&vocab=pbdb",
        "https://paleobiodb.org/data1.2/taxa/list.json?id=txn%3A38613&rel=all_parents&vocab=pbdb",
    ]


def test_inaturalist_requests_are_spaced_by_at_least_a_second(monkeypatch):
    monkeypatch.setattr(fetch, "MIN_INTERVAL", 0.25)
    assert sources._source_interval("inat") == 1.0
    assert sources._source_interval("itis") == 0.25
    monkeypatch.setattr(fetch, "MIN_INTERVAL", 3)
    assert sources._source_interval("inat") == 3


def test_verbose_messages_go_to_stderr(serve, capsys):
    serve({})
    for call, text in [
        (lambda: sources._itis_candidates("Homo", verbose=True), "Searching ITIS for Homo..."),
        (lambda: sources._itis_lineage("itis:1", verbose=True), "Retrieving lineage of itis:1..."),
        (lambda: sources._inat_candidates("Homo", verbose=True), "Searching iNaturalist for Homo..."),
        (lambda: sources._inat_lineage("inat:1", verbose=True), "Retrieving lineage of inat:1..."),
        (lambda: sources._pbdb_candidates("Homo", verbose=True),
         "Searching the Paleobiology Database for Homo..."),
        (lambda: sources._pbdb_lineage("pbdb:1", verbose=True), "Retrieving lineage of pbdb:1..."),
    ]:
        call()
        captured = capsys.readouterr()
        assert text in captured.err and captured.out == ""


def test_itis_synonyms_resolve_to_the_accepted_taxon_and_lineages_parse(serve):
    serve({
        "nameWOInd": solr(
            {"tsn": "1", "nameWInd": "Felis concolor", "acceptedTSN": ["2"]},
            {"tsn": "2", "nameWInd": "Puma concolor"},
        ),
        r"q=tsn%3A": solr({"tsn": "180092", "hierarchySoFarWRanks": [PATH]}),
    })
    assert sources._itis_candidates("Puma") == [
        {"id": "itis:2", "name": "Puma concolor", "synonym": False},
    ]
    assert sources._itis_candidates("Felis concolor") == [
        {"id": "itis:2", "name": "Puma concolor", "synonym": False},
    ]
    record = sources._itis_lineage("180092")
    assert record == {
        "lineage": ["Biota", "Animalia", "Chordata", "Homo sapiens"],
        "ranks": [None, "Kingdom", "Phylum", "Species"],
    }
    # A hierarchy given as a plain string is accepted; names may hold colons.
    serve({r"q=tsn%3A": solr({"hierarchySoFarWRanks": "5:$Kingdom:A$Genus:B: x$"})})
    assert sources._itis_lineage("itis:5")["lineage"] == ["Biota", "A", "B: x"]


def test_inaturalist_inactive_taxa_stand_for_their_replacements(serve):
    serve({"autocomplete": {"results": [
        {"id": 1, "name": "Puma concolor", "is_active": True},
        {"id": 2, "name": "Felis concolor", "is_active": False,
         "current_synonymous_taxon_ids": [1]},
        {"id": 3, "name": "Gone", "is_active": False, "current_synonymous_taxon_ids": None},
        {"id": 4, "name": "Gone too", "is_active": False, "current_synonymous_taxon_ids": []},
        {"id": 5, "name": "Moved", "current_synonymous_taxon_ids": [9.0]},
    ]}})
    assert sources._inat_candidates("x") == [
        {"id": "inat:1", "name": "Puma concolor", "synonym": False},
        {"id": "inat:9", "name": "Moved", "synonym": True},
    ]


def test_pbdb_lineages_drop_life_and_unranked_ranks(serve):
    serve({"all_parents": {"records": [
        {"orig_no": "1", "taxon_name": "Life", "taxon_rank": "unranked clade"},
        {"orig_no": "2", "taxon_name": "Animalia", "taxon_rank": "kingdom"},
        {"orig_no": "3", "taxon_name": "Dinosauria", "taxon_rank": "informal"},
        {"orig_no": "4", "taxon_name": "Rex"},
    ]}})
    assert sources._pbdb_lineage("pbdb:4") == {
        "lineage": ["Biota", "Animalia", "Dinosauria", "Rex"],
        "ranks": [None, "Kingdom", None, None],
    }
    # Only "Life" with the requested taxon: the root alone, as in R.
    serve({"all_parents": {"records": [{"orig_no": "1", "taxon_name": "Life"}]}})
    assert sources._pbdb_lineage("pbdb:1")["lineage"] == ["Biota"]


def test_synonyms_of_pbdb_resolve_to_the_accepted_taxon(serve):
    serve({"rel=exact": {"records": [
        {"orig_no": "64303", "taxon_name": "Anatotitan", "accepted_no": "38761"},
        {"orig_no": "38761", "taxon_name": "Edmontosaurus"},
    ]}})
    assert [c["id"] for c in sources._pbdb_candidates("a")] == ["pbdb:38761"]


# -- Malformed answers ---------------------------------------------------------

ITIS_CANDIDATES = [
    [], {}, {"response": []}, {"response": {}}, {"response": {"docs": "x"}},
    {"response": {"docs": [1]}}, solr({"nameWInd": "X"}), solr({"tsn": "1"}),
    solr({"tsn": "1", "nameWInd": 5}), solr({"tsn": 1.5, "nameWInd": "X"}),
    solr({"tsn": "1", "nameWInd": "X", "acceptedTSN": []}),
    solr({"tsn": "1", "nameWInd": "X", "acceptedTSN": "2"}),
    solr({"tsn": "1", "nameWInd": "X", "acceptedTSN": [[2]]}),
]


@pytest.mark.parametrize("payload", ITIS_CANDIDATES)
def test_itis_candidates_malformed(serve, payload):
    serve({"nameWOInd": payload})
    assert sources._itis_candidates("Homo") is None
    res = taxodist.taxo_resolve(["Homo"], source="itis", progress=False)
    assert res["status"][0] == "retrieval_error"


ITIS_LINEAGES = [
    [], {}, {"response": {}}, solr(), solr("x"), solr({}), solr({"hierarchySoFarWRanks": []}),
    solr({"hierarchySoFarWRanks": [5]}), solr({"hierarchySoFarWRanks": [""]}),
    solr({"hierarchySoFarWRanks": ["1:$"]}), solr({"hierarchySoFarWRanks": ["1:$Kingdom$"]}),
    solr({"hierarchySoFarWRanks": ["1:$Kingdom:A$$Genus:B$"]}),
    solr({"hierarchySoFarWRanks": ["1:$Kingdom:$"]}), solr({"hierarchySoFarWRanks": 3}),
]


@pytest.mark.parametrize("payload", ITIS_LINEAGES)
def test_itis_lineage_malformed(serve, payload):
    serve({r"q=tsn": payload})
    assert sources._itis_lineage("itis:1") is None
    res = taxodist.taxo_resolve(["itis:1"], source="itis", progress=False)
    assert res["status"][0] == "retrieval_error"


INAT_CANDIDATES = [
    [], {}, {"results": "x"}, {"results": [1]}, {"results": [{"id": 1}]},
    {"results": [{"id": 1, "name": 5, "is_active": True}]},
    # One bad row makes the whole answer malformed, even an ignorable one.
    {"results": [{"id": 1, "name": "A", "is_active": True}, {"name": 3}]},
    {"results": [{"name": "A", "is_active": True}]},
    {"results": [{"id": "1", "name": "A", "is_active": True}]},
    {"results": [{"id": True, "name": "A", "is_active": True}]},
    {"results": [{"id": 1.5, "name": "A", "is_active": True}]},
    {"results": [{"id": 1, "name": "A", "current_synonymous_taxon_ids": "x"}]},
    {"results": [{"id": 1, "name": "A", "current_synonymous_taxon_ids": ["x"]}]},
]


@pytest.mark.parametrize("payload", INAT_CANDIDATES)
def test_inat_candidates_malformed(serve, payload):
    serve({"autocomplete": payload})
    assert sources._inat_candidates("Homo") is None
    res = taxodist.taxo_resolve(["Homo"], source="inat", progress=False)
    assert res["status"][0] == "retrieval_error"


INAT_LINEAGES = [
    [], {}, {"results": "x"}, {"results": []}, {"results": [5]}, {"results": [{}]},
    {"results": [{"name": 3}]}, {"results": [{"name": "A", "ancestors": "x"}]},
    {"results": [{"name": "A", "ancestors": [1]}]},
    {"results": [{"name": "A", "ancestors": [{"rank": "kingdom"}]}]},
    {"results": [{"name": "A", "ancestors": [{"name": "B", "rank": 3}]}]},
    {"results": [{"name": "A", "rank": []}]},
]


@pytest.mark.parametrize("payload", INAT_LINEAGES)
def test_inat_lineage_malformed(serve, payload):
    serve({"/taxa/1$": payload})
    assert sources._inat_lineage("inat:1") is None
    res = taxodist.taxo_resolve(["inat:1"], source="inat", progress=False)
    assert res["status"][0] == "retrieval_error"


def test_inat_missing_ranks_are_missing_ranks(serve):
    serve({"/taxa/1$": {"results": [{"name": "A", "ancestors": [{"name": "B"}]}]}})
    assert sources._inat_lineage("inat:1") == {
        "lineage": ["Biota", "B", "A"], "ranks": [None, None, None],
    }


PBDB_CANDIDATES = [
    [], {}, {"records": "x"}, {"records": [1]}, {"records": [{}]},
    {"records": [{"orig_no": "1"}]}, {"records": [{"taxon_name": "A"}]},
    {"records": [{"orig_no": [1], "taxon_name": "A"}]},
    {"records": [{"orig_no": "1", "taxon_name": 3}]},
    {"records": [{"orig_no": "1", "taxon_name": "A", "accepted_no": {}}]},
]


@pytest.mark.parametrize("payload", PBDB_CANDIDATES)
def test_pbdb_candidates_malformed(serve, payload):
    serve({"rel=exact": payload})
    assert sources._pbdb_candidates("Homo") is None
    res = taxodist.taxo_resolve(["Homo"], source="pbdb", progress=False)
    assert res["status"][0] == "retrieval_error"


def _records(*records):
    return {"records": list(records)}


PBDB_LINEAGES = [
    [], {}, {"records": "x"}, {"records": []}, {"records": [1]},
    _records({"orig_no": "2", "taxon_name": "A"}),  # not the taxon itself
    _records({"orig_no": 1, "taxon_name": "A"}),
    _records({"taxon_name": "A"}),
    _records({"orig_no": "1", "taxon_name": 5}),
    _records({"orig_no": "1", "taxon_name": "A", "taxon_rank": 4}),
    _records({"orig_no": "0", "taxon_name": ""}, {"orig_no": "1", "taxon_name": "A"}),
]


@pytest.mark.parametrize("payload", PBDB_LINEAGES)
def test_pbdb_lineage_malformed(serve, payload):
    serve({"all_parents": payload})
    assert sources._pbdb_lineage("pbdb:1") is None
    res = taxodist.taxo_resolve(["pbdb:1"], source="pbdb", progress=False)
    assert res["status"][0] == "retrieval_error"


# -- Genome Taxonomy Database --------------------------------------------------

def test_gtdb_resolves_names_at_every_rank_and_identifiers():
    from tests.test_sources import fixture_request

    fetch.clear_cache()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sources, "_source_request", fixture_request)
        res = taxodist.taxo_resolve(
            ["escherichia", "Escherichia coli", "Pseudomonadota", "Fakeosaurus",
             "gtdb:g__Bacillus"],
            source="gtdb", progress=False,
        )
    fetch.clear_cache()
    assert list(res["status"]) == ["resolved"] * 3 + ["unresolved", "resolved"]
    assert [res["id"][i] for i in (0, 1, 2, 4)] == [
        "gtdb:g__Escherichia", "gtdb:s__Escherichia coli", "gtdb:p__Pseudomonadota",
        "gtdb:g__Bacillus",
    ]
    assert res["lineage"][0][:3] == ["Biota", "Bacteria", "Pseudomonadota"]
    assert res["ranks"][1] == [
        None, "Domain", "Phylum", "Class", "Order", "Family", "Genus", "Species",
    ]
    assert res["resolved_name"][2] == "Pseudomonadota"
    assert res.source == "Genome Taxonomy Database (GTDB)"
    assert res.source_url == "https://gtdb.ecogenomic.org"
    # The prefix is required: identifiers are not numbers.
    pattern = sources._source_id_pattern("gtdb")
    assert pattern.fullmatch("gtdb:g__Escherichia")
    assert not pattern.fullmatch("g__Escherichia")
    assert not pattern.fullmatch("gtdb:x__Escherichia")


def test_gtdb_handles_unexpected_answers_and_verbose_messages(monkeypatch, capsys):
    nothing = '{"d":null,"p":null,"c":null,"o":null,"f":null,"g":null,"s":null}'
    not_found = '{"detail":"Not Found"}'
    routes = {
        "partial/g__Odd$": (200, '{"d":"Bacteria"}'),
        "partial/g__Typed$": (
            200, '{"d":1,"p":null,"c":null,"o":null,"f":null,"g":null,"s":null}'
        ),
        "partial/g__Broken$": (500, ""),
        "partial/g__Text$": (200, "not json"),
        "partial/d__Dom$": (200, nothing),
        **{f"partial/{p}__Dom$": (404, not_found) for p in "gfocp"},
    }

    def request(source, method, url, body=None):
        for pattern, (status, text) in routes.items():
            if re.search(pattern, url):
                return {"status": status, "text": text}
        return {"status": 404, "text": not_found}

    fetch.clear_cache()
    monkeypatch.setattr(sources, "_source_request", request)
    for name in ("Odd", "Typed", "Broken", "Text"):
        assert sources._gtdb_candidates(name) is None
    assert sources._gtdb_lineage("gtdb:g__Odd") is None
    assert sources._gtdb_lineage("gtdb:g__Missing") is None
    # A domain has no partial taxonomy: the taxon itself is added.
    res = taxodist.taxo_resolve(["Dom"], source="gtdb", progress=False)
    assert res["id"][0] == "gtdb:d__Dom"
    assert res["lineage"][0] == ["Biota", "Dom"]
    assert res["ranks"][0] == [None, "Domain"]
    # Failed requests are retrieval errors, not absences.
    res = taxodist.taxo_resolve(["Broken", "gtdb:g__Broken"], source="gtdb", progress=False)
    assert list(res["status"]) == ["retrieval_error"] * 2
    fetch.clear_cache()
    capsys.readouterr()
    sources._gtdb_candidates("Dom", verbose=True)
    assert "Searching the Genome Taxonomy Database for Dom..." in capsys.readouterr().err
    sources._gtdb_lineage("gtdb:d__Dom", verbose=True)
    assert "Retrieving lineage of gtdb:d__Dom..." in capsys.readouterr().err
    fetch.clear_cache()


def test_gtdb_requests_follow_the_documented_urls(monkeypatch):
    seen = []
    fetch.clear_cache()
    monkeypatch.setattr(
        sources, "_source_request",
        lambda source, method, url, body=None: seen.append(url) or {"status": None, "text": None},
    )
    sources._gtdb_candidates("escherichia coli")
    sources._gtdb_lineage("gtdb:g__Escherichia")
    fetch.clear_cache()
    assert seen == [
        "https://gtdb-api.ecogenomic.org/taxonomy/partial/s__Escherichia%20coli",
        "https://gtdb-api.ecogenomic.org/taxonomy/partial/g__Escherichia",
    ]
