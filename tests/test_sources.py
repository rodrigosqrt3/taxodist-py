"""
Open Tree Taxonomy and NCBI Taxonomy sources, and compare_sources().

Requests are answered from real responses stored in fixtures/sources (shared
with the R and Julia implementations; see tools/record_source_fixtures.R in
the R package); a request without a stored response behaves as a failed
request.
"""

import json
import os
import re
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
import requests

import taxodist
import taxodist.fetch as fetch
import taxodist.sources as sources

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "sources")


def fixture_path(name):
    return os.path.join(FIXTURES, name)


def read_fixture_response(name):
    path = fixture_path(name)
    if not os.path.exists(path):
        return {"status": None, "text": None}
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    # An empty file stands for 204 (no content), the answer of WoRMS to an
    # unknown name.
    if not text.strip():
        return {"status": 204, "text": ""}
    # GTDB answers an unknown taxon with 404 and a {"detail": ...} body.
    if name.startswith("gtdb_") and text.startswith('{"detail"'):
        return {"status": 404, "text": text}
    return {"status": 200, "text": text}


def fixture_slug(value):
    return re.sub(r"[^a-z0-9]+", "_", urllib.parse.unquote(value).lower())


def fixture_query(url, key):
    return re.sub(rf".*[?&]{key}=([^&]*).*", r"\1", url)


def fixture_last(url, pattern):
    return re.sub(pattern, r"\1", url)


def rest_fixture(source, url):
    """Fixture of a request to the GBIF, Catalogue of Life, or WoRMS APIs."""
    if source == "gbif":
        if "/species/match?" in url:
            name = f"gbif_match_{fixture_slug(fixture_query(url, 'name'))}.json"
        elif "/dataset/" in url:
            name = "gbif_dataset.json"
        elif url.endswith("/parents"):
            name = f"gbif_parents_{fixture_last(url, r'.*/species/([0-9]+)/parents$')}.json"
        elif "/species?" in url:
            name = f"gbif_species_{fixture_slug(fixture_query(url, 'name'))}.json"
        else:
            name = f"gbif_info_{fixture_last(url, r'.*/species/([0-9]+)$')}.json"
    elif source == "col":
        if "/nameusage/search" in url:
            name = f"col_search_{fixture_slug(fixture_query(url, 'q'))}.json"
        elif url.endswith("/classification"):
            name = (
                "col_classification_"
                f"{fixture_last(url, r'.*/taxon/([A-Za-z0-9]+)/classification$')}.json"
            )
        elif "/dataset?" in url:
            q = fixture_query(url, "q") if re.search(r"[?&]q=", url) else None
            name = "col_datasets_largest.json" if q is None else f"col_datasets_{fixture_slug(q)}.json"
        elif "/taxon/" in url:
            name = f"col_taxon_{fixture_last(url, r'.*/taxon/([A-Za-z0-9]+)$')}.json"
        else:
            name = "col_dataset.json"
    elif source == "irmng":
        if "AphiaRecordsByMatchNames" in url:
            slug = fixture_slug(fixture_query(url, "scientificnames%5B%5D"))
            name = f"irmng_matchnames_{slug}.json"
        elif "AphiaRecordsByName" in url:
            slug = fixture_slug(fixture_last(url, r"^.*/AphiaRecordsByName/([^?]*)\?.*$"))
            name = f"irmng_records_{slug}.json"
        else:
            name = (
                "irmng_class_"
                f"{fixture_last(url, r'.*/AphiaClassificationByIRMNG_ID/([0-9]+)$')}.json"
            )
    elif source == "bold":
        if "/TaxonSearch?" in url:
            name = f"bold_search_{fixture_slug(fixture_query(url, 'taxName'))}.json"
        else:
            name = f"bold_tree_{fixture_query(url, 'taxId')}.json"
    elif source == "wikidata":
        query = urllib.parse.unquote(fixture_query(url, "query"))
        if "wdt:P171*" in query:
            item = re.sub(r".*wd:(Q[0-9]+) .*", r"\1", query)
            name = f"wikidata_lineage_{item}.json"
        else:
            term = re.sub(r'.*wdt:P225 "([^"]*)".*', r"\1", query)
            name = f"wikidata_search_{fixture_slug(term)}.json"
    else:
        if "AphiaRecordsByMatchNames" in url:
            slug = fixture_slug(fixture_query(url, "scientificnames%5B%5D"))
            name = f"worms_matchnames_{slug}.json"
        elif "AphiaRecordsByName" in url:
            slug = fixture_slug(fixture_last(url, r"^.*/AphiaRecordsByName/([^?]*)\?.*$"))
            name = f"worms_records_{slug}.json"
        else:
            name = (
                "worms_class_"
                f"{fixture_last(url, r'.*/AphiaClassificationByAphiaID/([0-9]+)$')}.json"
            )
    return read_fixture_response(name)


def new_source_fixture(source, url):
    """Fixture of a request to the ITIS, iNaturalist, or PBDB APIs."""
    if source == "itis":
        if re.search(r"[?&]q=tsn", url):
            name = f"itis_tsn_{fixture_last(url, r'^.*[?&]q=tsn%3A([0-9]+).*$')}.json"
        else:
            query = urllib.parse.unquote(fixture_query(url, "q"))
            query = re.sub(r'^nameWOInd:"(.*)"$', r"\1", query)
            name = f"itis_search_{fixture_slug(query)}.json"
    elif source == "inat":
        if "/taxa/autocomplete?" in url:
            name = f"inat_search_{fixture_slug(fixture_query(url, 'q'))}.json"
        else:
            name = f"inat_taxon_{fixture_last(url, r'.*/taxa/([0-9]+)$')}.json"
    elif re.search(r"[?&]name=", url):
        name = f"pbdb_name_{fixture_slug(fixture_query(url, 'name'))}.json"
    else:
        identifier = urllib.parse.unquote(fixture_query(url, "id"))
        name = f"pbdb_parents_{re.sub('^txn:', '', identifier)}.json"
    return read_fixture_response(name)


def fixture_request(source, method, url, body=None):
    if source in ("gbif", "col", "worms", "irmng", "bold", "wikidata"):
        return rest_fixture(source, url)
    if source in ("itis", "inat", "pbdb"):
        return new_source_fixture(source, url)
    if source == "gtdb":
        taxon = fixture_last(url, r".*/taxonomy/partial/(.*)$")
        return read_fixture_response(f"gtdb_partial_{fixture_slug(taxon)}.json")
    if url.endswith("/taxonomy/about"):
        return read_fixture_response("ott_about.json")
    if url.endswith("/tnrs/match_names"):
        return read_fixture_response(
            "ott_match_names_approx.json" if body.get("do_approximate_matching")
            else "ott_match_names.json"
        )
    if url.endswith("/taxonomy/taxon_info"):
        return read_fixture_response(f"ott_taxon_info_{body['ott_id']}.json")
    if "esearch.fcgi" in url:
        term = urllib.parse.unquote(re.sub(r".*[?&]term=([^&]*).*", r"\1", url))
        name = re.sub(r'^"(.*)"\[.*$', r"\1", term).lower()
        field = "scientific" if "[Scientific Name]" in term else "all"
        return read_fixture_response(
            f"ncbi_esearch_{re.sub(r'[^a-z0-9]+', '_', name)}_{field}.json"
        )
    if "efetch.fcgi" in url:
        ids = urllib.parse.unquote(re.sub(r".*[?&]id=([^&]*).*", r"\1", url)).split(",")
        taxa = []
        for identifier in ids:
            path = fixture_path(f"ncbi_taxon_{identifier}.xml")
            if os.path.exists(path):
                taxon = ET.parse(path).getroot().find("./Taxon")
                taxa.append(ET.tostring(taxon, encoding="unicode"))
        return {"status": 200, "text": "<TaxaSet>" + "".join(taxa) + "</TaxaSet>"}
    return {"status": None, "text": None}


def failing_request(source, method, url, body=None):
    return {"status": None, "text": None}


@pytest.fixture
def local_sources(monkeypatch):
    """Answer source requests with ``request`` (default: the fixtures)."""
    def install(request=fixture_request):
        fetch.clear_cache()
        monkeypatch.setattr(sources, "_source_request", request)
    install()
    yield install
    fetch.clear_cache()


NAMES = [
    "Homo", "Pan", "Mus", "Drosophila", "Nereis", "Quercus",
    "Fakeosaurus", "human", "Homo sapiens",
]
IDS = {
    "ott": ["ott:770309", "417957"], "ncbi": ["ncbi:9606", "9598"],
    "gbif": ["gbif:2436435", "2436437"], "col": ["col:636X2", "col:6D2G"],
    "worms": ["worms:1455976", "137094"],
    "itis": ["itis:180092", "180091"], "inat": ["inat:43584", "43583"],
    "pbdb": ["pbdb:38613", "40901"],
    "gtdb": ["gtdb:g__Escherichia", "gtdb:s__Escherichia coli"],
    "irmng": ["irmng:1206683", "1035772"], "bold": ["bold:4523", "12439"],
    "wikidata": ["wikidata:Q35255", "wikidata:Q15978631", "wikidata:Q5"],
}
# Names added for one source: a synonym that resolves to its accepted taxon
# (ITIS, PBDB, IRMNG) and an inactive taxon (iNaturalist).
EXTRA = {"itis": ["Felis concolor"], "inat": ["Felis concolor coryi"], "pbdb": ["Anatotitan"],
         "irmng": ["Anatotitan"]}
# Names used instead of NAMES and EXTRA: GTDB has only Bacteria and Archaea.
ONLY = {"gtdb": ["Escherichia", "escherichia coli", "Bacillus", "Methanobrevibacter",
                 "Pseudomonadota", "Fakeosaurus"]}
WITHIN = {"ott": "Metazoa", "ncbi": "Metazoa", "gbif": "Animalia", "col": "Animalia",
          "worms": "Animalia", "itis": "Animalia", "inat": "Animalia", "pbdb": "Animalia",
          "gtdb": "Bacteria", "irmng": "Animalia", "bold": "Animalia", "wikidata": "Animalia"}


def test_resolutions_reproduce_the_recorded_expectations(local_sources):
    with open(fixture_path("expected_resolutions.json"), encoding="utf-8") as handle:
        expected = json.load(handle)
    assert set(expected) == set(IDS) | {
        f"{source}_within_{WITHIN[source].lower()}" for source in IDS
    }
    for key, exp in expected.items():
        source = key.split("_within_")[0]
        within = WITHIN[source] if "_within_" in key else None
        res = taxodist.taxo_resolve(
            ONLY.get(source, NAMES + EXTRA.get(source, [])) + IDS[source],
            source=source, progress=False,
            ambiguity="first", within=within,
        )
        assert res.source == exp["source"], key
        assert res.source_url == exp["source_url"], key
        assert len(res) == len(exp["records"])
        for i, rec in enumerate(exp["records"]):
            info = f"{key} {rec['input']}"
            row = res.iloc[i]
            assert row["input"] == rec["input"], info
            assert row["resolved_name"] == rec["resolved_name"], info
            assert row["status"] == rec["status"], info
            assert row["id"] == rec["id"], info
            assert row["n_candidates"] == rec["n_candidates"], info
            depth = row["lineage_depth"]
            assert (None if pd.isna(depth) else int(depth)) == rec["lineage_depth"], info
            assert row["lineage"] == rec["lineage"], info
            assert row["ranks"] == rec["ranks"], info
            assert list(row["candidates"]["id"]) == [c["id"] for c in rec["candidates"]], info
            assert list(row["candidates"]["name"]) == [c["name"] for c in rec["candidates"]], info


def test_external_sources_resolve_the_expected_taxa(local_sources):
    ott = taxodist.taxo_resolve(["Homo", "Nereis", "Fakeosaurus"], source="ott", progress=False)
    assert list(ott["id"]) == ["ott:770309", "ott:305738", None]
    assert list(ott["status"]) == ["resolved", "resolved", "unresolved"]
    assert ott["lineage"][0][-3:] == ["Hominidae", "Homininae", "Homo"]
    assert ott["lineage"][0][0] == "life"
    assert ott["ranks"][0][-1] == "Genus"
    assert ott.source.startswith("Open Tree Taxonomy 3.7")

    with pytest.warns(UserWarning, match="Drosophila"):
        ncbi = taxodist.taxo_resolve(["Mus", "Drosophila", "human"], source="ncbi", progress=False)
    # The nominotypical subgenus Mus (Mus) is not counted as a homonym.
    assert ncbi["id"][0] == "ncbi:10088"
    assert ncbi["status"][0] == "resolved"
    # Drosophila is a true homonym (a fly and a fungus); the fly has the lower ID.
    assert ncbi["id"][1] == "ncbi:7215"
    assert ncbi["status"][1] == "ambiguous"
    # A common name is matched through "All Names".
    assert ncbi["resolved_name"][2] == "Homo sapiens"
    assert ncbi["lineage"][0][0] == "cellular organisms"
    assert ncbi.source == "NCBI Taxonomy"


def test_duplicated_inputs_and_progress(local_sources, capsys):
    res = taxodist.taxo_resolve([" Homo ", "Homo", "Pan"], source="ott")
    assert list(res["input"]) == [" Homo ", "Homo", "Pan"]
    assert list(res["id"]) == ["ott:770309", "ott:770309", "ott:417957"]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Resolving taxa [1/2]: Homo" in captured.err
    assert "Resolving taxa [2/2]: Pan" in captured.err


def test_resolutions_from_other_sources_feed_every_matrix_function(local_sources, tmp_path):
    res = taxodist.taxo_resolve(["Homo", "Pan", "Mus", "Quercus"], source="ott", progress=False)
    d = taxodist.distance_matrix(res, progress=False)
    assert d.loc["Homo", "Pan"] < d.loc["Homo", "Mus"] < d.loc["Homo", "Quercus"]
    assert isinstance(taxodist.taxo_tree(res, progress=False), taxodist.TaxodistTree)
    ranked = taxodist.distance_matrix(res, progress=False, metric="ranked")
    assert ranked.loc["Homo", "Pan"] < ranked.loc["Homo", "Quercus"]

    bundle = taxodist.taxo_bundle(res, progress=False)
    assert bundle["source"]["name"].startswith("Open Tree Taxonomy")
    path = tmp_path / "bundle.json"
    taxodist.write_taxodist_bundle(bundle, str(path))
    back = taxodist.read_taxodist_bundle(str(path))
    assert back["source"]["name"] == bundle["source"]["name"]
    assert list(back["resolution"]["id"]) == list(res["id"])
    np.testing.assert_array_equal(back["matrix"].to_numpy(), d.to_numpy())

    bundle2 = taxodist.taxo_bundle(["Homo", "Pan"], source="ncbi", progress=False)
    assert bundle2["source"]["name"] == "NCBI Taxonomy"
    assert bundle2["source"]["url"] == "https://www.ncbi.nlm.nih.gov/taxonomy"


def test_failed_requests_are_retrieval_errors(local_sources):
    local_sources(failing_request)
    ott = taxodist.taxo_resolve(["Homo", "770309"], source="ott", progress=False)
    assert list(ott["status"]) == ["retrieval_error", "retrieval_error"]
    assert ott.source == "Open Tree Taxonomy"
    assert ott.source_url == "https://tree.opentreeoflife.org/about/taxonomy-version"
    ncbi = taxodist.taxo_resolve(["Homo", "ncbi:9606"], source="ncbi", progress=False)
    assert list(ncbi["status"]) == ["retrieval_error", "retrieval_error"]


def test_a_candidate_whose_lineage_cannot_be_retrieved_is_a_retrieval_error(local_sources):
    def request(source, method, url, body=None):
        if "taxon_info" in url:
            return {"status": 500, "text": ""}
        return fixture_request(source, method, url, body)

    local_sources(request)
    res = taxodist.taxo_resolve(["Homo"], source="ott", progress=False)
    assert res["status"][0] == "retrieval_error"
    assert list(res["candidates"][0]["id"]) == ["ott:770309"]
    assert res["n_candidates"][0] == 1
    inside = taxodist.taxo_resolve(["Homo"], source="ott", progress=False, within="Metazoa")
    assert inside["status"][0] == "retrieval_error"


def test_within_restricts_candidates_of_external_sources(local_sources):
    plants = taxodist.taxo_resolve(
        ["Homo", "Quercus"], source="ott", progress=False, within="Chloroplastida"
    )
    assert list(plants["status"]) == ["unresolved", "resolved"]
    assert list(plants["n_candidates"]) == [0, 1]


def test_taxo_sources_describes_every_source():
    s = taxodist.taxo_sources()
    assert list(s["id"]) == [
        "taxonomicon", "ott", "ncbi", "gbif", "col", "worms", "itis", "inat", "pbdb",
        "gtdb", "irmng", "bold", "wikidata",
    ]
    assert len(s) == 13
    assert list(s.columns) == ["id", "name", "url", "id_prefix", "ranks", "licence", "citation"]
    assert all(s["citation"].str.len() > 0)
    assert list(s["id_prefix"]) == [
        "", "ott:", "ncbi:", "gbif:", "col:", "worms:", "itis:", "inat:", "pbdb:", "gtdb:",
        "irmng:", "bold:", "wikidata:",
    ]
    assert list(s["ranks"][6:]) == [
        "ranked taxa only", "ranked taxa only", "ranked and unranked clades",
        "ranked taxa only", "ranked taxa only", "ranked taxa only",
        "ranked and unranked clades",
    ]
    assert list(s["name"][6:]) == [
        "Integrated Taxonomic Information System (ITIS)", "iNaturalist Taxonomy",
        "The Paleobiology Database", "Genome Taxonomy Database (GTDB)",
        "Interim Register of Marine and Nonmarine Genera (IRMNG)",
        "Barcode of Life Data System (BOLD)", "Wikidata",
    ]
    assert list(s["licence"][9:]) == [
        "CC BY-SA 4.0", "CC BY 4.0",
        "See the BOLD data use policy; cite the database and the date of retrieval", "CC0",
    ]
    assert list(s["url"][10:]) == [
        "https://www.irmng.org", "https://boldsystems.org", "https://www.wikidata.org",
    ]


def test_sources_are_validated():
    with pytest.raises(ValueError, match="Unknown taxonomic source"):
        taxodist.taxo_resolve(["Homo"], source="gsp")
    with pytest.raises(TypeError, match="single string"):
        taxodist.taxo_resolve(["Homo"], source=["ott", "ncbi"])
    with pytest.raises(TypeError, match="single string"):
        taxodist.taxo_resolve(["Homo"], source=None)


def test_source_ranks_follow_the_taxonomicon_convention():
    assert sources._normalize_source_rank(
        ["genus", "no rank", "clade", "cellular root", "", None, "Superfamily",
         "no rank - terminal", " species group ", "UNRANKED", "KINGDOM", "unranked"]
    ) == ["Genus", None, "Clade", None, None, None, "Superfamily", None, "Species group",
          None, "Kingdom", None]


def test_nested_candidates_of_the_same_name_are_not_homonyms():
    outer = fetch._outermost_candidates
    assert outer([["a", "Mus"], ["a", "Mus", "Mus (Mus)"], ["b", "Mus"], None]) == [
        True, False, True, True,
    ]
    assert outer([["a", "x"]]) == [True]


def test_the_taxonomicon_ignores_nominotypical_subgenera_when_resolving(monkeypatch):
    fetch.clear_cache()
    monkeypatch.setattr(fetch, "_taxo_search_details", lambda *a, **k: {
        "status": "ok",
        "results": pd.DataFrame({"id": ["2", "1"], "name": ["Mus (Mus)", "Mus"]}),
    })

    def lineage(identifier, **kwargs):
        if identifier == "1":
            return ["Biota", "Rodentia", "Mus"]
        return ["Biota", "Rodentia", "Mus", "Mus (Mus)"]

    monkeypatch.setattr(fetch, "get_lineage_by_id", lineage)
    res = fetch.taxo_resolve(["Mus"], progress=False)
    assert res["status"][0] == "resolved"
    assert res["id"][0] == "1"
    assert res["n_candidates"][0] == 1
    assert res.source == "The Taxonomicon"


def test_the_taxonomicon_id_lookup_ignores_nominotypical_subgenera(monkeypatch):
    fetch.clear_cache()
    search = """
    <table>
      <tr><td>Mus (Mus)</td><td><a class="Valid" href="TaxonTree.aspx?id=2&src=0">t</a></td></tr>
      <tr><td>Mus</td><td><a class="Valid" href="TaxonTree.aspx?id=1&src=0">t</a></td></tr>
    </table>
    """
    response = Mock(status_code=200)
    response.text = search
    monkeypatch.setattr(fetch, "_http_get", lambda url: response)

    def lineage(identifier, **kwargs):
        if identifier == "1":
            return ["Biota", "Rodentia", "Mus"]
        return ["Biota", "Rodentia", "Mus", "Mus (Mus)"]

    monkeypatch.setattr(fetch, "get_lineage_by_id", lineage)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fetch._lookup_taxonomicon_id("Mus") == ("1", "found")
    fetch.clear_cache()


def test_the_ncbi_request_rate_depends_on_the_api_key(monkeypatch):
    monkeypatch.setattr(fetch, "MIN_INTERVAL", 0)
    monkeypatch.setattr(sources, "NCBI_API_KEY", "")
    assert sources._source_interval("ncbi") == 0.4
    monkeypatch.setattr(sources, "NCBI_API_KEY", "abc")
    assert sources._source_interval("ncbi") == 0.12
    assert "api_key=abc" in sources._ncbi_url("esearch.fcgi", {"db": "taxonomy"})
    assert sources._source_interval("ott") == 0
    monkeypatch.setattr(fetch, "MIN_INTERVAL", "bad")
    assert sources._source_interval("ott") == 0
    monkeypatch.setattr(fetch, "MIN_INTERVAL", 0.5)
    assert sources._source_interval("ncbi") == 0.5
    monkeypatch.setattr(sources, "NCBI_API_KEY", 123)
    assert sources._ncbi_api_key() == ""
    monkeypatch.setattr(sources, "NCBI_API_KEY", None)
    monkeypatch.setenv("NCBI_API_KEY", "fromenv")
    assert sources._ncbi_api_key() == "fromenv"
    monkeypatch.delenv("NCBI_API_KEY")
    assert sources._ncbi_api_key() == ""
    url = sources._ncbi_url("esearch.fcgi", {"term": '"Homo sapiens"[All Names]'})
    assert url == (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        "?term=%22Homo%20sapiens%22%5BAll%20Names%5D&tool=taxodist"
    )


def test_ncbi_merged_identifiers_and_malformed_responses_are_handled():
    fetch.clear_cache()
    sources._ncbi_parse_taxa("not xml")
    sources._ncbi_parse_taxa("<Other><Taxon><TaxId>1</TaxId></Taxon></Other>")
    assert "src_ncbi_lin_1" not in fetch._taxodist_cache
    xml = (
        "<TaxaSet><Taxon><TaxId>2</TaxId><ScientificName>B</ScientificName>"
        "<Rank>genus</Rank><AkaTaxIds><TaxId>3</TaxId></AkaTaxIds>"
        "<LineageEx><Taxon><TaxId>1</TaxId><ScientificName>A</ScientificName>"
        "<Rank>no rank</Rank></Taxon></LineageEx></Taxon></TaxaSet>"
    )
    sources._ncbi_parse_taxa(xml)
    merged = fetch._taxodist_cache["src_ncbi_lin_3"]
    assert merged == {"lineage": ["A", "B"], "ranks": [None, "Genus"]}
    # A node without a rank is unranked.
    sources._ncbi_parse_taxa(
        "<TaxaSet><Taxon><TaxId>5</TaxId><ScientificName>C</ScientificName>"
        "</Taxon></TaxaSet>"
    )
    assert fetch._taxodist_cache["src_ncbi_lin_5"] == {"lineage": ["C"], "ranks": [None]}
    assert sources._parse_json(None) is None
    assert sources._parse_json("{not json") is None
    fetch.clear_cache()


def response(status, content=b""):
    mock = Mock(status_code=status)
    mock.content = content
    return mock


def test_external_requests_are_built_and_throttled_per_source(monkeypatch):
    monkeypatch.setattr(sources, "NCBI_API_KEY", "")
    seen = []
    monkeypatch.setattr(fetch, "_throttle", lambda source, interval: seen.append((source, interval)))
    with patch.object(
        fetch._http_session, "request", return_value=response(200, b'{"a":1}')
    ) as request:
        res = sources._source_request("ott", "POST", "http://example.org", body={"a": 1})
    assert res == {"status": 200, "text": '{"a":1}'}
    assert seen == [("ott", 0)]
    args, kwargs = request.call_args
    assert args == ("POST", "http://example.org")
    assert kwargs["data"] == b'{"a": 1}'
    assert kwargs["headers"] == {"Content-Type": "application/json"}

    with patch.object(
        fetch._http_session, "request", side_effect=requests.exceptions.ConnectionError()
    ) as request:
        assert sources._source_request("ncbi", "GET", "http://example.org") == {
            "status": None, "text": None,
        }
    assert request.call_count == fetch.MAX_TRIES
    assert seen[-1] == ("ncbi", 0.4)

    # Server errors and refused requests (429) are retried; the last response
    # is returned. Other client errors are not retried.
    pauses = []
    monkeypatch.setattr(fetch, "_sleep", pauses.append)
    with patch.object(
        fetch._http_session, "request",
        side_effect=[response(429), response(200, b"ok")],
    ) as request:
        assert sources._source_request("ncbi", "GET", "http://x") == {"status": 200, "text": "ok"}
    assert request.call_count == 2
    assert pauses == [1]
    with patch.object(fetch._http_session, "request", return_value=response(429)) as request:
        assert sources._source_request("ncbi", "GET", "http://x")["status"] == 429
    assert request.call_count == fetch.MAX_TRIES
    with patch.object(
        fetch._http_session, "request",
        side_effect=[response(503), response(200, "Ã©".encode("utf-8"))],
    ) as request:
        assert sources._source_request("ott", "GET", "http://x") == {"status": 200, "text": "Ã©"}
    assert request.call_count == 2
    with patch.object(fetch._http_session, "request", return_value=response(404)) as request:
        assert sources._source_request("ott", "GET", "http://x")["status"] == 404
    assert request.call_count == 1
    with patch.object(fetch._http_session, "request", return_value=response(500)) as request:
        assert sources._source_request("ott", "GET", "http://x")["status"] == 500
    assert request.call_count == fetch.MAX_TRIES


def test_throttling_is_per_source(monkeypatch):
    sleeps = []
    monkeypatch.setattr(fetch, "_throttle_sleep", sleeps.append)
    monkeypatch.setattr(fetch, "_last_request", {})
    fetch._throttle("ncbi", 10)
    fetch._throttle("ott", 10)
    assert sleeps == []
    fetch._throttle("ncbi", 10)
    assert len(sleeps) == 1 and 9 < sleeps[0] <= 10


def test_compare_sources_compares_distances_across_sources(local_sources, capsys):
    cmp = taxodist.compare_sources(
        ["Homo", "Pan", "Mus", "Quercus", "Fakeosaurus", "Homo"],
        sources=["ott", "ncbi"], permutations=99, seed=42, progress=False,
    )
    assert isinstance(cmp, taxodist.TaxodistSourceComparison)
    assert cmp.shared == ["Homo", "Pan", "Mus", "Quercus"]
    assert len(cmp.taxa) == 6
    assert {"status_ott", "id_ncbi", "depth_ncbi"} <= set(cmp.taxa.columns)
    assert list(cmp.taxa["status_ott"]) == [
        "resolved", "resolved", "resolved", "resolved", "unresolved", "resolved",
    ]
    assert cmp.taxa["depth_ott"].isna().tolist() == [False] * 4 + [True, False]
    assert list(cmp.agreement["n_taxa"]) == [4]
    assert cmp.agreement["spearman"][0] > 0.9
    assert 0 < cmp.agreement["p_value"][0] <= 1
    assert list(cmp.matrices["ott"].index) == cmp.shared
    assert cmp.metric == "reciprocal" and cmp.permutations == 99
    text = str(cmp)
    assert "Comparison of taxonomic sources" in text
    assert "Taxa resolved in every source: 4 of 6" in text
    assert "Median lineage depth: ott " in text
    assert repr(cmp) == text
    with pytest.raises(AttributeError):
        cmp.missing

    no_test = taxodist.compare_sources(
        ["Homo", "Pan", "Mus"], sources=["ott", "ncbi"], permutations=0,
        within={"ott": "Metazoa"}, progress=False,
    )
    assert np.isnan(no_test.agreement["p_value"][0])
    shared_within = taxodist.compare_sources(
        ["Homo", "Pan", "Mus"], sources=("ott", "ncbi"), permutations=0,
        within="Metazoa", progress=False,
    )
    assert shared_within.shared == ["Homo", "Pan", "Mus"]
    single = taxodist.compare_sources(
        ["Homo", "Pan", "Mus"], sources=["ott", "ncbi"], permutations=0,
        within=["Metazoa"], progress=False,
    )
    assert single.shared == ["Homo", "Pan", "Mus"]


def test_compare_sources_matches_r(local_sources):
    # Spearman correlations and the taxa table computed by R's
    # compare_sources() on the same fixtures (permutations = 0).
    taxa = ["Homo", "Pan", "Mus", "Quercus", "Drosophila", "Nereis", "Fakeosaurus", "Homo"]
    expected = {"reciprocal": 1.0, "path": 0.95487986864796792, "ranked": 0.94575073060740711}
    for metric, value in expected.items():
        cmp = taxodist.compare_sources(
            taxa, sources=["ott", "ncbi"], permutations=0, metric=metric, progress=False,
        )
        assert cmp.agreement["spearman"][0] == pytest.approx(value, abs=1e-14), metric
        assert np.isnan(cmp.agreement["p_value"][0])
    assert list(cmp.taxa["status_ncbi"]) == [
        "resolved", "resolved", "resolved", "resolved", "ambiguous", "resolved",
        "unresolved", "resolved",
    ]
    assert list(cmp.taxa["id_ott"]) == [
        "ott:770309", "ott:417957", "ott:1068778", "ott:791121", "ott:34907",
        "ott:305738", None, "ott:770309",
    ]
    assert cmp.taxa["depth_ott"].tolist() == [33, 33, 31, 20, 32, 17, pd.NA, 33]
    assert cmp.taxa["depth_ncbi"].tolist() == [30, 30, 29, 19, 35, 15, pd.NA, 30]
    assert cmp.shared == ["Homo", "Pan", "Mus", "Quercus", "Drosophila", "Nereis"]


def test_compare_sources_without_shared_taxa_prints_na(local_sources):
    local_sources(failing_request)
    cmp = taxodist.compare_sources(
        ["Homo", "Pan", "Mus"], sources=["ott", "ncbi"], progress=False
    )
    assert cmp.shared == []
    assert np.isnan(cmp.agreement["spearman"][0])
    assert "Median lineage depth: ott NA, ncbi NA" in str(cmp)


def test_compare_sources_validates_its_arguments(local_sources):
    with pytest.raises(ValueError, match="at least two"):
        taxodist.compare_sources(["a", "b", "c"], sources=["ott"])
    with pytest.raises(ValueError, match="at least two"):
        taxodist.compare_sources(["a", "b", "c"], sources="ott")
    with pytest.raises(ValueError, match="at least two"):
        taxodist.compare_sources(["a", "b", "c"], sources=["ott", "ott"])
    with pytest.raises(ValueError, match="Unknown"):
        taxodist.compare_sources(["a", "b", "c"], sources=["ott", "gsp"])
    with pytest.raises(ValueError, match="at least three"):
        taxodist.compare_sources(["a", "b"], sources=["ott", "ncbi"])
    with pytest.raises(ValueError, match="at least three"):
        taxodist.compare_sources("abc", sources=["ott", "ncbi"])
    with pytest.raises(ValueError, match="non-negative"):
        taxodist.compare_sources(["a", "b", "c"], sources=["ott", "ncbi"], permutations=-1)
    with pytest.raises(ValueError, match="non-negative"):
        taxodist.compare_sources(["a", "b", "c"], sources=["ott", "ncbi"], permutations=True)
    with pytest.raises(TypeError, match="metric"):
        taxodist.compare_sources(["a", "b", "c"], sources=["ott", "ncbi"], metric=None)
    with pytest.raises(ValueError, match="keyed by source"):
        taxodist.compare_sources(
            ["Homo", "Pan", "Mus"], sources=["ott", "ncbi"], within=["a", "b"],
            progress=False,
        )


def test_the_mantel_statistic_handles_degenerate_inputs():
    rng = np.random.default_rng(1)
    a = pd.DataFrame([[0, 1, 2], [1, 0, 3], [2, 3, 0]], dtype=float)
    b = pd.DataFrame([[0, np.inf, 2], [np.inf, 0, 3], [2, 3, 0]], dtype=float)
    r, p = sources._mantel(a, b, 10, rng)
    assert np.isnan(r) and np.isnan(p)
    flat = pd.DataFrame([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    assert np.isnan(sources._mantel(a, flat, 10, rng)[0])
    r, p = sources._mantel(a, a, 9, rng)
    assert r == pytest.approx(1)
    assert 0.1 <= p <= 1
    assert np.isnan(sources._spearman(np.array([1.0]), np.array([2.0])))
    # Ties get average ranks, as in R.
    x = np.array([1.0, 2.0, 2.0, 3.0])
    y = np.array([1.0, 3.0, 2.0, 4.0])
    assert sources._spearman(x, y) == pytest.approx(0.9486832980505138)


def test_average_ranks_equal_scipy_rankdata():
    from scipy.stats import rankdata

    rng = np.random.default_rng(3)
    for values in (
        [3.0, 1.0, 2.0], [1.0, 1.0, 1.0], [2.0, 1.0, 2.0, 3.0, 3.0, 3.0],
        rng.integers(0, 5, 40).astype(float), rng.random(25),
    ):
        np.testing.assert_array_equal(sources._average_ranks(values), rankdata(values))
    assert list(sources._average_ranks([0.5, 0.25, 0.5])) == [2.5, 1.0, 2.5]


class FixedPermutations:
    """Stand-in random generator returning given permutations in turn."""

    def __init__(self, perms):
        self.perms = list(perms)

    def permutation(self, n):
        return np.array(self.perms.pop(0))


def test_mantel_p_value_is_one_plus_count_over_one_plus_permutations():
    m = pd.DataFrame(
        [[0, 1, 2, 3], [1, 0, 4, 5], [2, 4, 0, 6], [3, 5, 6, 0]], dtype=float
    )
    # The identity reproduces the observed correlation (counted); the
    # reversal gives a lower one (not counted).
    rng = FixedPermutations([[0, 1, 2, 3], [3, 2, 1, 0], [0, 1, 2, 3]])
    r, p = sources._mantel(m, m, 3, rng)
    assert r == pytest.approx(1)
    assert p == pytest.approx((1 + 2) / (1 + 3))


def test_verbose_resolution_reports_each_request(local_sources, capsys):
    taxodist.taxo_resolve(["Homo", "Pan"], source="ott", progress=False, verbose=True)
    assert "Matching 2 names in the Open Tree Taxonomy" in capsys.readouterr().err
    taxodist.taxo_resolve(["Mus"], source="ott", progress=False, verbose=True)
    captured = capsys.readouterr()
    out = captured.err
    assert captured.out == ""
    assert "Matching 1 name in the Open Tree Taxonomy" in out
    assert "Retrieving lineage of ott:1068778" in out
    taxodist.taxo_resolve(["Quercus"], source="ncbi", progress=False, verbose=True)
    assert "Searching NCBI Taxonomy for Quercus" in capsys.readouterr().err
    fetch.clear_cache()
    taxodist.taxo_resolve(["Quercus"], source="ncbi", progress=False, verbose=True)
    assert "Retrieving 1 lineage from NCBI Taxonomy" in capsys.readouterr().err
    fetch.clear_cache()
    taxodist.taxo_resolve(["Quercus", "Mus"], source="ncbi", progress=False, verbose=True)
    assert "Retrieving 3 lineages from NCBI Taxonomy" in capsys.readouterr().err


def test_results_are_cached(local_sources):
    calls = []

    def counting(source, method, url, body=None):
        calls.append(url)
        return fixture_request(source, method, url, body)

    local_sources(counting)
    first = taxodist.taxo_resolve(["Homo", "Mus"], source="ott", progress=False)
    n = len(calls)
    second = taxodist.taxo_resolve(["Homo", "Mus"], source="ott", progress=False)
    assert len(calls) == n
    assert list(first["id"]) == list(second["id"])
    # Cached lineages are private copies.
    second["lineage"][0].append("x")
    third = taxodist.taxo_resolve(["Homo", "ott:770309"], source="ott", progress=False)
    assert third["lineage"][0][-1] == "Homo"
    assert third["lineage"][1][-1] == "Homo"
    calls.clear()
    taxodist.taxo_resolve(["Quercus", "Fakeosaurus", "9606"], source="ncbi", progress=False)
    n = len(calls)
    again = taxodist.taxo_resolve(["Quercus", "Fakeosaurus", "9606"], source="ncbi", progress=False)
    assert len(calls) == n
    assert list(again["status"]) == ["resolved", "unresolved", "resolved"]


def test_missing_metadata_and_failed_lineage_batches_are_tolerated(local_sources):
    def request(source, method, url, body=None):
        if url.endswith("/taxonomy/about"):
            return {"status": 200, "text": '{"version": "9.9", "source": "ott9.9"}'}
        if "efetch.fcgi" in url:
            return {"status": 503, "text": ""}
        return fixture_request(source, method, url, body)

    local_sources(request)
    about = sources._ott_about()
    assert about == {
        "name": "Open Tree Taxonomy 9.9 (ott9.9)",
        "url": "https://tree.opentreeoflife.org/about/taxonomy-version",
    }
    # The name was found but its lineage could not be retrieved.
    res = taxodist.taxo_resolve(["Quercus"], source="ncbi", progress=False)
    assert res["status"][0] == "retrieval_error"
    assert res["n_candidates"][0] == 0


def test_malformed_answers_are_failures(local_sources):
    def request(source, method, url, body=None):
        if url.endswith("/tnrs/match_names"):
            return {"status": 200, "text": "[1, 2]"}
        if "esearch.fcgi" in url:
            return {"status": 200, "text": '{"header": {}}'}
        if url.endswith("/taxonomy/taxon_info"):
            return {"status": 200, "text": '{"lineage": []}'}
        return fixture_request(source, method, url, body)

    local_sources(request)
    ott = taxodist.taxo_resolve(["Homo", "770309"], source="ott", progress=False)
    assert list(ott["status"]) == ["retrieval_error", "retrieval_error"]
    ncbi = taxodist.taxo_resolve(["Homo"], source="ncbi", progress=False)
    assert ncbi["status"][0] == "retrieval_error"


def test_ott_synonyms_and_inexact_matches_come_last(local_sources):
    match = {
        "results": [{
            "name": "Alpha",
            "matches": [
                {"is_synonym": True, "taxon": {"ott_id": 1, "name": "Alpha"}},
                {"is_synonym": False, "taxon": {"ott_id": 2, "name": "Alpha"}},
                {"is_synonym": False, "taxon": {"ott_id": 3, "name": "Beta"}},
            ],
        }],
    }
    lineages = {
        1: {"name": "Alpha", "rank": "genus",
            "lineage": [{"name": "Z", "rank": "family"}, {"name": "life"}]},
        2: {"name": "Alpha", "rank": "genus", "lineage": [{"name": "life", "rank": "no rank"}]},
    }

    def request(source, method, url, body=None):
        if url.endswith("/tnrs/match_names"):
            return {"status": 200, "text": json.dumps(match)}
        if url.endswith("/taxonomy/taxon_info"):
            return {"status": 200, "text": json.dumps(lineages[body["ott_id"]])}
        return {"status": None, "text": None}

    local_sources(request)
    res = taxodist.taxo_resolve(["Alpha"], source="ott", progress=False, ambiguity="first")
    assert res["status"][0] == "ambiguous"
    assert list(res["candidates"][0]["id"]) == ["ott:2", "ott:1"]
    assert res["lineage"][0] == ["life", "Alpha"]
    assert res["ranks"][0] == [None, "Genus"]
    assert res.source == "Open Tree Taxonomy"
    with pytest.raises(ValueError, match="Ambiguous"):
        taxodist.taxo_resolve(["Alpha"], source="ott", progress=False, ambiguity="error")

# -- GBIF, Catalogue of Life, and WoRMS ---------------------------------------

def route_request(routes):
    """
    A request function answering with the first route whose pattern matches
    the URL: a string is a 200 response, a dict is returned as is.
    """
    def request(source, method, url, body=None):
        for pattern, answer in routes.items():
            if re.search(pattern, url):
                if isinstance(answer, dict):
                    return answer
                return {"status": 200, "text": answer}
        return {"status": None, "text": None}
    return request


def test_gbif_resolves_names_synonyms_and_identifiers(local_sources):
    with pytest.warns(UserWarning, match="Drosophila"):
        res = taxodist.taxo_resolve(
            ["Homo", "Nereis", "Fakeosaurus", "2436437", "gbif:2436435", "Drosophila"],
            source="gbif", progress=False,
        )
    assert list(res["id"][:2]) == ["gbif:2436435", "gbif:2308106"]
    assert list(res["status"][:5]) == [
        "resolved", "resolved", "unresolved", "resolved", "resolved",
    ]
    assert res["lineage"][0][0] == "Biota"
    assert res["lineage"][0][-2:] == ["Hominidae", "Homo"]
    assert res["ranks"][0][:2] == [None, "Kingdom"]
    assert res["ranks"][0][-1] == "Genus"
    assert res["resolved_name"][3] == "Pan"
    assert res.source == "GBIF Backbone Taxonomy (2023-08-28)"
    assert res["status"][5] == "ambiguous"
    assert res["n_candidates"][5] == 2
    inside = taxodist.taxo_resolve(
        ["Nereis"], source="gbif", progress=False, within="Animalia"
    )
    assert inside["status"][0] == "resolved"


def test_gbif_follows_synonyms_to_the_accepted_taxon_and_tolerates_failures(local_sources):
    local_sources(route_request({
        "/species/2/parents$": '[{"canonicalName":"Animalia","rank":"KINGDOM"}]',
        "/species/2$": '{"canonicalName":"Accepted","rank":"GENUS"}',
        "/species/1$": '{"canonicalName":"Old","rank":"GENUS","acceptedKey":2}',
    }))
    res = taxodist.taxo_resolve(["1"], source="gbif", progress=False)
    assert res["resolved_name"][0] == "Accepted"
    assert res["lineage"][0] == ["Biota", "Animalia", "Accepted"]
    assert sources._gbif_info("2")["key"] == "2"
    # Cached records are private copies.
    sources._gbif_info("2")["key"] = "x"
    assert sources._gbif_info("2")["key"] == "2"

    local_sources(route_request({
        "/species/3$": '{"rank":"GENUS"}',
        "/species/4$": '{"canonicalName":"X","rank":"GENUS"}',
    }))
    # No name, or no parents: the lineage cannot be retrieved.
    assert taxodist.taxo_resolve(["3"], source="gbif", progress=False)["status"][0] == "retrieval_error"
    assert taxodist.taxo_resolve(["4"], source="gbif", progress=False)["status"][0] == "retrieval_error"
    local_sources(failing_request)
    res = taxodist.taxo_resolve(["Homo"], source="gbif", progress=False)
    assert res["status"][0] == "retrieval_error"
    assert res.source == "GBIF Backbone Taxonomy"
    assert res.source_url == "https://www.gbif.org/dataset/d7dddbf4-2cf0-4f39-9b2a-bb099caae36c"


def test_gbif_candidates_keep_the_accepted_record_of_an_identifier_first(local_sources, capsys):
    local_sources(route_request({
        r"/species\?": json.dumps({"results": [
            {"key": 10, "taxonomicStatus": "SYNONYM", "acceptedKey": 20},
            {"key": 20, "taxonomicStatus": "ACCEPTED"},
        ]}),
        "/species/20$": '{"canonicalName":"Zed","rank":"GENUS"}',
    }))
    candidates = sources._gbif_candidates("Zed")
    assert candidates == [{"id": "gbif:20", "name": "Zed", "synonym": False}]
    capsys.readouterr()
    sources._gbif_candidates("Zed", verbose=True)
    assert capsys.readouterr().err == ""
    fetch.clear_cache()
    sources._gbif_candidates("Zed", verbose=True)
    assert "Searching the GBIF Backbone for Zed" in capsys.readouterr().err
    sources._gbif_lineage("gbif:20", verbose=True)
    assert "Retrieving lineage of gbif:20" in capsys.readouterr().err


def test_gbif_metadata_without_a_publication_date_is_tolerated(local_sources):
    local_sources(route_request({"/dataset/": "[]"}))
    assert sources._gbif_about() == {
        "name": "GBIF Backbone Taxonomy",
        "url": "https://www.gbif.org/dataset/d7dddbf4-2cf0-4f39-9b2a-bb099caae36c",
    }
    assert sources._gbif_about()["name"] == "GBIF Backbone Taxonomy"
    local_sources(route_request({"/species\\?": "[1]", "/species/9$": "[1]"}))
    assert sources._gbif_candidates("X") is None
    assert sources._gbif_info("9") is None


def test_the_catalogue_of_life_resolves_names_synonyms_and_identifiers(local_sources):
    res = taxodist.taxo_resolve(
        ["Homo", "Nereis", "Fakeosaurus", "col:636X2"], source="col", progress=False,
    )
    assert res["id"][0] == "col:636X2"
    assert list(res["status"]) == ["resolved", "resolved", "unresolved", "resolved"]
    assert res["lineage"][0][:3] == ["Biota", "Eukaryota", "Animalia"]
    assert res["lineage"][0][-1] == "Homo"
    assert res["ranks"][0][-1] == "Genus"
    assert res.source == "Catalogue of Life 2026 Base"
    assert res.source_url == "https://doi.org/10.48580/dgzzv"
    # Synonyms of Mus resolve to the accepted genus only.
    mus = taxodist.taxo_resolve(["Mus"], source="col", progress=False)
    assert mus["id"][0] == "col:5VV3"
    # Without the prefix, an alphanumeric identifier is a name.
    local_sources(route_request({"nameusage/search": '{"result":[]}'}))
    assert taxodist.taxo_resolve(["636X2"], source="col", progress=False)["status"][0] == "unresolved"


def test_catalogue_of_life_lineages_synonyms_metadata_and_failures(local_sources, capsys):
    def usage(identifier, status, parent=None):
        return {"id": identifier, "status": status, "parentId": parent,
                "name": {"scientificName": f"n {identifier}"}}

    classification = [{"id": "r", "name": "Root", "rank": "kingdom"}, {"id": "s", "name": "Self"}]
    # Accepted: ancestors then the usage; synonym: ends at the accepted taxon.
    accepted = sources._col_lineage_from(classification[:1], usage("s", "accepted"))
    assert accepted == {"lineage": ["Biota", "Root", "n s"], "ranks": [None, "Kingdom", None]}
    synonym = sources._col_lineage_from(classification, usage("s", "synonym", "a"))
    assert synonym["lineage"] == ["Biota", "Root"]

    local_sources(route_request({
        "/dataset/3LR/taxon/X1/classification$":
            '[{"id":"r","name":"Root","rank":"kingdom"}]',
        "/dataset/3LR/taxon/X1$":
            '{"id":"X1","status":"accepted","name":{"scientificName":"Xus","rank":"genus"}}',
        "/dataset/3LR/taxon/X2/classification$": "[]",
        "/dataset/3LR/taxon/X2$": '{"id":"X2","status":"accepted"}',
        "/dataset/3LR$": '{"title":"Catalogue of Life"}',
    }))
    res = taxodist.taxo_resolve(["col:X1"], source="col", progress=False)
    assert res["resolved_name"][0] == "Xus"
    capsys.readouterr()
    sources._col_lineage("col:X1", verbose=True)
    assert capsys.readouterr().err == ""
    fetch.clear_cache()
    sources._col_lineage("col:X1", verbose=True)
    assert "Retrieving lineage of col:X1" in capsys.readouterr().err
    # A usage without a name, one without a classification, and unknown ids.
    assert taxodist.taxo_resolve(["col:X2"], source="col", progress=False)["status"][0] == "retrieval_error"
    assert taxodist.taxo_resolve(["col:X3"], source="col", progress=False)["status"][0] == "retrieval_error"
    # Metadata without a version or DOI falls back to the title and site.
    about = sources._col_about()
    assert about == {"name": "Catalogue of Life", "url": "https://www.catalogueoflife.org"}
    assert sources._col_about() == about
    local_sources(route_request({"/dataset/3LR$": '{"title":"CoL","version":"2","doi":"10.1/x"}'}))
    assert sources._col_about() == {"name": "CoL 2", "url": "https://doi.org/10.1/x"}
    local_sources(route_request({"/dataset/3LR$": '{"doi":"10.1/y"}'}))
    assert sources._col_about() == {"name": "Catalogue of Life", "url": "https://doi.org/10.1/y"}
    local_sources(failing_request)
    assert sources._col_about()["name"] == "Catalogue of Life"
    assert sources._col_candidates("Homo") is None
    assert taxodist.taxo_resolve(["Homo"], source="col", progress=False)["status"][0] == "retrieval_error"
    fetch.clear_cache()
    capsys.readouterr()
    sources._col_candidates("Homo", verbose=True)
    assert "Searching the Catalogue of Life for Homo" in capsys.readouterr().err
    local_sources(route_request({"/dataset/3LR$": "[]"}))
    assert sources._col_about()["name"] == "Catalogue of Life"


def test_the_catalogue_of_life_release_can_be_pinned_and_is_validated(local_sources, monkeypatch):
    monkeypatch.delenv("TAXODIST_COL_DATASET", raising=False)
    monkeypatch.setattr(sources, "COL_DATASET", "317052")
    seen = []

    def request(source, method, url, body=None):
        seen.append(url)
        return {"status": 200, "text": '{"result":[]}'}

    local_sources(request)
    sources._col_candidates("Homo")
    assert any("/dataset/317052/nameusage/search" in url for url in seen)
    for bad in ["a b", "", 3, ["a"]]:
        monkeypatch.setattr(sources, "COL_DATASET", bad)
        with pytest.raises(ValueError, match="ChecklistBank dataset key"):
            sources._col_dataset()
    monkeypatch.setattr(sources, "COL_DATASET", None)
    assert sources._col_dataset() == "3LR"
    monkeypatch.setenv("TAXODIST_COL_DATASET", "abc1")
    assert sources._col_dataset() == "abc1"
    monkeypatch.setenv("TAXODIST_COL_DATASET", "a b")
    with pytest.raises(ValueError, match="ChecklistBank dataset key"):
        sources._col_dataset()


def test_col_dataset_short_names(monkeypatch):
    monkeypatch.delenv("TAXODIST_COL_DATASET", raising=False)
    expected = {"wfo": "2004", "fungorum": "2073", "lpsn": "2015",
                "unite": "30477", "algaebase": "304756", "ioc": "2036",
                "clements": "2013", "mdd": "9802", "reptiles": "1008",
                "fishbase": "1010", "eschmeyer": "316854", "ictv": "1014",
                "osf": "1021", "nemys": "2302", "spiders": "56185",
                "ants": "54937", "odonata": "1020", "collembola": "316842",
                "forams": "1157", "ostracoda": "1175", "plecoptera": "1065",
                "mollusca": "1130"}
    assert len(expected) == 22
    assert set(expected) == set(sources._COL_ALIASES)
    for alias, key in expected.items():
        monkeypatch.setattr(sources, "COL_DATASET", alias)
        assert sources._col_dataset() == key
        monkeypatch.setattr(sources, "COL_DATASET", alias.upper())
        assert sources._col_dataset() == key
    monkeypatch.setenv("TAXODIST_COL_DATASET", "WfO")
    assert sources._col_dataset() == "2004"
    monkeypatch.setenv("TAXODIST_COL_DATASET", "3LR")
    assert sources._col_dataset() == "3LR"


def test_the_col_environment_variable_takes_precedence_over_the_module_variable(monkeypatch):
    # Same order as R's .col_dataset(): the environment variable (shared by the
    # R, Python, and Julia implementations) first, then the setting, then "3LR".
    monkeypatch.setattr(sources, "COL_DATASET", "317052")
    monkeypatch.setenv("TAXODIST_COL_DATASET", "9999")
    assert sources._col_dataset() == "9999"
    monkeypatch.setenv("TAXODIST_COL_DATASET", "")
    assert sources._col_dataset() == "317052"
    monkeypatch.delenv("TAXODIST_COL_DATASET")
    assert sources._col_dataset() == "317052"
    monkeypatch.setattr(sources, "COL_DATASET", None)
    assert sources._col_dataset() == "3LR"
    with pytest.raises(ValueError, match=r"COL_DATASET \(or TAXODIST_COL_DATASET\) must be one ChecklistBank dataset key"):
        monkeypatch.setenv("TAXODIST_COL_DATASET", "no way")
        sources._col_dataset()


def test_ncbi_api_key_follows_the_setting_then_the_environment(monkeypatch):
    monkeypatch.setattr(sources, "NCBI_API_KEY", None)
    monkeypatch.setenv("NCBI_API_KEY", "envkey")
    assert sources._ncbi_api_key() == "envkey"
    monkeypatch.setattr(sources, "NCBI_API_KEY", "setkey")
    assert sources._ncbi_api_key() == "setkey"
    monkeypatch.setattr(sources, "NCBI_API_KEY", 5)
    assert sources._ncbi_api_key() == ""


def test_worms_resolves_names_synonyms_and_identifiers(local_sources):
    res = taxodist.taxo_resolve(
        ["Homo", "Pan", "Mus", "137094", "worms:1455976"], source="worms", progress=False,
    )
    assert list(res["status"]) == ["resolved", "unresolved", "resolved", "resolved", "resolved"]
    assert [res["id"][0], res["id"][2]] == ["worms:1455976", "worms:993615"]
    assert res["lineage"][0][0] == "Biota"
    assert res["resolved_name"][3] == "Delphinus delphis"
    assert res["ranks"][3][-1] == "Species"
    assert res.source == "World Register of Marine Species (WoRMS)"
    assert res.source_url == "https://www.marinespecies.org"


def test_worms_handles_unaccepted_names_missing_fields_and_failures(local_sources, capsys):
    local_sources(route_request({
        "AphiaRecordsByName/Old": json.dumps([
            {"AphiaID": 1, "scientificname": "Old", "status": "unaccepted",
             "valid_AphiaID": 2, "valid_name": "New"},
            {"AphiaID": 2, "scientificname": "New", "status": "accepted"},
        ]),
        "AphiaRecordsByName/Bare":
            '[{"AphiaID":5,"scientificname":"Bare","status":"accepted"}]',
        "AphiaRecordsByName/Bad": {"status": 500, "text": ""},
        "AphiaRecordsByName/Json": "{not json",
        "ByAphiaID/2$":
            '{"AphiaID":1,"scientificname":"Biota","child":{"AphiaID":2,"scientificname":"New"}}',
        "ByAphiaID/5$": "{}",
    }))
    old = sources._worms_candidates("Old")
    assert old == [{"id": "worms:2", "name": "New", "synonym": False}]
    bare = sources._worms_candidates("Bare")
    assert bare == [{"id": "worms:5", "name": "Bare", "synonym": False}]
    assert sources._worms_candidates("Bare") == bare
    assert sources._worms_candidates("Bad") is None
    assert sources._worms_candidates("Json") is None
    resolved = taxodist.taxo_resolve(["Old"], source="worms", progress=False)
    assert resolved["lineage"][0] == ["Biota", "New"]
    assert resolved["ranks"][0] == [None, None]
    assert taxodist.taxo_resolve(["Bare"], source="worms", progress=False)["status"][0] == "retrieval_error"
    assert taxodist.taxo_resolve(["Bad"], source="worms", progress=False)["status"][0] == "retrieval_error"
    assert sources._worms_lineage("worms:2")["lineage"] == ["Biota", "New"]
    assert taxodist.taxo_resolve(["9"], source="worms", progress=False)["status"][0] == "retrieval_error"
    fetch.clear_cache()
    capsys.readouterr()
    sources._worms_candidates("Old", verbose=True)
    assert "Searching WoRMS for Old" in capsys.readouterr().err
    sources._worms_lineage("worms:2", verbose=True)
    assert "Retrieving lineage of worms:2" in capsys.readouterr().err


def test_rest_source_helpers():
    assert sources._or_else(None, 1) == 1
    assert sources._or_else(2, 1) == 2
    assert sources._source_id_pattern("col").fullmatch("col:636X2")
    assert not sources._source_id_pattern("col").fullmatch("636X2")
    assert not sources._source_id_pattern("col").fullmatch("col:63 6")
    assert sources._source_id_pattern("gbif").fullmatch("gbif:12")
    assert sources._source_id_pattern("gbif").fullmatch("12")
    assert not sources._source_id_pattern("gbif").fullmatch("gbif:x")
    assert sources._query_string({"name": "Homo sapiens", "limit": "100"}) == (
        "name=Homo%20sapiens&limit=100"
    )
    # A synonym ranks after accepted records; one record per identifier.
    assert sources._candidate_list(
        ["a", "b", "a"], ["A", "B", "A2"], [True, False, False]
    ) == [
        {"id": "b", "name": "B", "synonym": False},
        {"id": "a", "name": "A2", "synonym": False},
    ]
    with pytest.raises(ValueError, match="'worms'"):
        sources._match_source("gsp")


def test_resolutions_from_the_rest_sources_feed_matrices_and_bundles(local_sources, tmp_path):
    for source in ("gbif", "col", "worms"):
        res = taxodist.taxo_resolve(["Homo", "Mus", "Nereis"], source=source, progress=False)
        d = taxodist.distance_matrix(res, progress=False)
        assert np.isfinite(d.to_numpy()).all()
        bundle = taxodist.taxo_bundle(res, progress=False)
        assert bundle["source"]["name"] == res.source
        path = tmp_path / f"{source}.json"
        taxodist.write_taxodist_bundle(bundle, str(path))
        back = taxodist.read_taxodist_bundle(str(path))
        assert list(back["resolution"]["id"]) == list(res["id"])


# -- IRMNG, BOLD, and Wikidata -------------------------------------------------

def test_irmng_resolves_names_synonyms_and_identifiers_like_worms(local_sources, capsys):
    res = taxodist.taxo_resolve(
        ["Homo", "Anatotitan", "Fakeosaurus", "irmng:1206683", "1035772"],
        source="irmng", progress=False, ambiguity="first",
    )
    status = list(res["status"])
    assert [status[i] for i in (0, 2, 3, 4)] == ["resolved", "unresolved", "resolved", "resolved"]
    assert status[1] in ("resolved", "ambiguous")
    assert res["lineage"][0][:2] == ["Biota", "Animalia"]
    assert res["ranks"][4][-1] == "Genus"
    assert res.source == "Interim Register of Marine and Nonmarine Genera (IRMNG)"
    assert res.source_url == "https://www.irmng.org"
    fetch.clear_cache()
    capsys.readouterr()
    sources._irmng_candidates("Homo", verbose=True)
    assert "Searching IRMNG for Homo" in capsys.readouterr().err
    sources._irmng_lineage("irmng:1035772", verbose=True)
    assert "Retrieving lineage of irmng:1035772" in capsys.readouterr().err


def test_aphia_sources_use_their_own_endpoints_and_fields(local_sources):
    seen = []

    def request(source, method, url, body=None):
        seen.append((source, url))
        if "AphiaRecordsByName" in url:
            return {"status": 200, "text": json.dumps([
                {"IRMNG_ID": 1, "valid_IRMNG_ID": 2, "AphiaID": 8, "scientificname": "Old",
                 "valid_name": "New", "status": "synonym"},
            ])}
        return {"status": None, "text": None}

    local_sources(request)
    assert sources._irmng_candidates("Old") == [{"id": "irmng:2", "name": "New", "synonym": True}]
    sources._irmng_lineage("irmng:2")
    sources._worms_lineage("worms:3")
    assert seen == [
        ("irmng", "https://www.irmng.org/rest/AphiaRecordsByName/Old?like=false&marine_only=false"),
        ("irmng", "https://www.irmng.org/rest/AphiaClassificationByIRMNG_ID/2"),
        ("worms", "https://www.marinespecies.org/rest/AphiaClassificationByAphiaID/3"),
    ]


def test_bold_resolves_names_and_identifiers_with_the_division_below_the_root(local_sources):
    res = taxodist.taxo_resolve(
        ["Homo", "Homo sapiens", "Fakeosaurus", "bold:4523", "12439"],
        source="bold", progress=False,
    )
    assert list(res["status"]) == ["resolved", "resolved", "unresolved", "resolved", "resolved"]
    assert res["lineage"][0][:3] == ["Biota", "Animalia", "Chordata"]
    # The division has no rank, and BOLD's own ranks are kept.
    assert res["ranks"][0][:3] == [None, None, "Phylum"]
    assert res["ranks"][1][-2:] == ["Genus", "Species"]
    assert res.source == "Barcode of Life Data System (BOLD)"
    assert res.source_url == "https://boldsystems.org"


def test_bold_handles_unexpected_answers_and_verbose_messages(local_sources, capsys):
    local_sources(route_request({
        "taxName=Odd": '{"top_matched_names":[{"taxon":"Odd"}]}',
        "taxName=Lost": '{"total_matched_names":0}',
        "taxName=None": '{"top_matched_names":[]}',
        "taxId=1&": "[]",
        "taxId=2&": '{"2":{"taxon":"Loop","parentid":3},"3":{"taxon":"Back","parentid":2}}',
        "taxId=3&": '{"3":{"taxon":"Top"}}',
        "taxId=4&": '{"4":{"taxon":"Same","tax_division":"Same"}}',
        "taxId=5&": '{"5":{"taxon":"Leaf","parentid":6,"tax_rank":"genus","tax_division":"Animalia"},'
                    '"6":{"taxon":"Mid","tax_rank":"phylum"}}',
        "taxId=6&": '{"6":{"taxon":"Odd","parentid":[1]}}',
    }))
    assert sources._bold_candidates("Odd") is None
    assert sources._bold_candidates("Lost") is None
    assert sources._bold_candidates("None") == []
    assert sources._bold_lineage("bold:1") is None
    # A cycle is not a lineage.
    assert sources._bold_lineage("bold:2") is None
    assert sources._bold_lineage("bold:6") is None
    # Without a division the lineage starts below the root; a taxon named as
    # its division is not repeated.
    assert sources._bold_lineage("bold:3")["lineage"] == ["Biota", "Top"]
    assert sources._bold_lineage("bold:4")["lineage"] == ["Biota", "Same"]
    five = sources._bold_lineage("bold:5")
    assert five == {"lineage": ["Biota", "Animalia", "Mid", "Leaf"],
                    "ranks": [None, None, "Phylum", "Genus"]}
    assert sources._bold_lineage("bold:5") == five
    fetch.clear_cache()
    capsys.readouterr()
    sources._bold_candidates("Odd", verbose=True)
    assert "Searching BOLD for Odd" in capsys.readouterr().err
    sources._bold_lineage("bold:3", verbose=True)
    assert "Retrieving lineage of bold:3" in capsys.readouterr().err


def test_bold_requests_follow_the_documented_urls(local_sources):
    seen = []
    local_sources(lambda source, method, url, body=None: seen.append(url)
                  or {"status": None, "text": None})
    sources._bold_candidates("Homo sapiens")
    sources._bold_lineage("bold:4523")
    assert seen == [
        "https://v4.boldsystems.org/index.php/API_Tax/TaxonSearch?taxName=Homo%20sapiens&fuzzy=false",
        "https://v4.boldsystems.org/index.php/API_Tax/TaxonData?taxId=4523&dataTypes=basic"
        "&includeTree=true",
    ]


def test_wikidata_resolves_names_homonyms_and_identifiers(local_sources):
    res = taxodist.taxo_resolve(
        ["Homo", "Mus", "Fakeosaurus", "wikidata:Q35255", "wikidata:Q5"],
        source="wikidata", progress=False, ambiguity="first",
    )
    assert list(res["status"]) == [
        "resolved", "ambiguous", "unresolved", "resolved", "retrieval_error",
    ]
    assert res["n_candidates"][1] == 2
    assert res["lineage"][0][:2] == ["Biota", "Eukaryota"]
    assert res["lineage"][3][-1] == "Puma concolor"
    # Wikidata has many unranked clades.
    assert sum(rank is None for rank in res["ranks"][0]) > 10
    assert res["ranks"][0][-1] == "Genus"
    assert sources._source_interval("wikidata") == 1
    assert res.source == "Wikidata"
    assert res.source_url == "https://www.wikidata.org"
    # The identifier must be an item.
    assert sources._wikidata_lineage("wikidata:Q1; DROP") is None
    pattern = sources._source_id_pattern("wikidata")
    assert pattern.fullmatch("wikidata:Q5")
    assert not pattern.fullmatch("Q5")
    assert not pattern.fullmatch("wikidata:5")


def _binding(t, name, parent=None, rank=None):
    def item(q):
        return {"type": "uri", "value": f"http://www.wikidata.org/entity/{q}"}

    row = {"t": item(t), "name": {"type": "literal", "value": name}}
    if parent is not None:
        row["parent"] = item(parent)
    if rank is not None:
        row["rank"] = {"type": "literal", "value": rank}
    return row


def _answer(rows):
    return json.dumps({"results": {"bindings": rows}})


def test_wikidata_handles_unexpected_answers_several_parents_and_verbose_messages(
    local_sources, capsys
):
    lineage_rows = [
        _binding("Q10", "Leaf", "Q30", "species"), _binding("Q10", "Leaf", "Q20", "species"),
        _binding("Q20", "Mid", "Q40", "clade"), _binding("Q30", "Other", "Q40"),
        _binding("Q40", "Biota"),
    ]
    local_sources(route_request({
        "wdt%3AP225%20%22Odd%22": '{"results":{"bindings":[{"item":{"value":"http://x/notanitem"}}]}}',
        "wdt%3AP225%20%22Lost%22": '{"results":{}}',
        "wdt%3AP225%20%22Odder%22": '{"results":{"bindings":[{"item":5}]}}',
        "wdt%3AP225%20%22Fine%22": '{"results":{"bindings":[{"item":{"value":"http://x/Q9"}},'
                                  '{"item":{"value":"http://x/Q2"}}]}}',
        "wdt%3AP225%20%22None%22": '{"results":{"bindings":[]}}',
        "wd%3AQ10%20": _answer(lineage_rows),
        "wd%3AQ11%20": _answer([_binding("Q99", "Elsewhere")]),
        "wd%3AQ12%20": _answer([_binding("Q12", "Top", None, "genus")]),
        "wd%3AQ13%20": _answer([{"t": {"value": "http://x/Q13"}, "name": {"value": 5}}]),
        "wd%3AQ14%20": _answer([{"t": {"value": "http://x/Q14"}, "name": {"value": "A"},
                                  "parent": {"value": "http://x/Q14"}}]),
        "wd%3AQ15%20": _answer([1]),
    }))
    assert sources._wikidata_candidates("Odd") is None
    assert sources._wikidata_candidates("Lost") is None
    assert sources._wikidata_candidates("Odder") is None
    assert sources._wikidata_candidates("None") == []
    # Names are capitalised, items ordered by number.
    assert sources._wikidata_candidates("fine") == [
        {"id": "wikidata:Q2", "name": "Fine", "synonym": False},
        {"id": "wikidata:Q9", "name": "Fine", "synonym": False},
    ]
    # Of several parents the lowest item number is followed; the clade has no
    # rank; the chain reaches "Biota", so no root is added.
    lineage = sources._wikidata_lineage("wikidata:Q10")
    assert lineage == {"lineage": ["Biota", "Mid", "Leaf"], "ranks": [None, None, "Species"]}
    assert sources._wikidata_lineage("wikidata:Q10") == lineage
    # The taxon must be in its own lineage.
    assert sources._wikidata_lineage("wikidata:Q11") is None
    # A top node other than "Biota" gets the synthetic root.
    assert sources._wikidata_lineage("wikidata:Q12") == {
        "lineage": ["Biota", "Top"], "ranks": [None, "Genus"],
    }
    assert sources._wikidata_lineage("wikidata:Q13") is None
    # A taxon that is its own parent ends the chain.
    assert sources._wikidata_lineage("wikidata:Q14")["lineage"] == ["Biota", "A"]
    assert sources._wikidata_lineage("wikidata:Q15") is None
    fetch.clear_cache()
    capsys.readouterr()
    sources._wikidata_candidates("Odd", verbose=True)
    assert "Searching Wikidata for Odd" in capsys.readouterr().err
    sources._wikidata_lineage("wikidata:Q10", verbose=True)
    assert "Retrieving lineage of wikidata:Q10" in capsys.readouterr().err


def test_wikidata_queries_are_the_documented_sparql(local_sources):
    seen = []
    local_sources(lambda source, method, url, body=None: seen.append(urllib.parse.unquote(url))
                  or {"status": None, "text": None})
    sources._wikidata_candidates('ho"mo\\')
    sources._wikidata_lineage("wikidata:Q5")
    base = "https://query.wikidata.org/sparql?format=json&query="
    assert seen == [
        base + 'SELECT DISTINCT ?item WHERE { ?item wdt:P225 "Homo" . ?item wdt:P171 [] . } LIMIT 50',
        base + "SELECT ?t ?name ?rank ?parent WHERE { wd:Q5 wdt:P171* ?t . ?t wdt:P225 ?name . "
        'OPTIONAL { ?t wdt:P105 ?r . ?r rdfs:label ?rank . FILTER(LANG(?rank) = "en") } '
        "OPTIONAL { ?t wdt:P171 ?parent } }",
    ]


BAD_BODIES = [
    '"just a string"', "42", "[1, 2]", '{"results": "x"}', '{"result": 5}',
    '{"results": [{"key": null}]}', '{"result": [{"usage": {"status": "accepted"}}]}',
]


@pytest.mark.parametrize("body", BAD_BODIES)
def test_the_new_sources_treat_unexpected_shapes_as_failed_requests(local_sources, body):
    local_sources(lambda source, method, url, body_=None: {"status": 200, "text": body})
    assert sources._irmng_candidates("Homo") is None
    assert sources._bold_candidates("Homo") is None
    assert sources._wikidata_candidates("Homo") is None
    for source in ("irmng", "bold", "wikidata"):
        res = taxodist.taxo_resolve(["Homo"], source=source, progress=False)
        assert res["status"][0] == "retrieval_error", (source, body)
    for identifier in ("irmng:1", "bold:1", "wikidata:Q1"):
        source = identifier.split(":")[0]
        res = taxodist.taxo_resolve([identifier], source=source, progress=False)
        assert res["status"][0] == "retrieval_error", identifier


# -- Fuzzy matching of names ---------------------------------------------------

FUZZY_CASES = [
    ("gbif", "Homo sapiem", "Homo sapiens", "gbif:2436436"),
    ("worms", "Delphinus delfis", "Delphinus delphis", "worms:137094"),
    ("irmng", "Tyrannosaurus rexx", "Tyrannosaurus rex", "irmng:11241064"),
    ("ott", "Quercus roburr", "Quercus robur", "ott:239659"),
]


@pytest.mark.parametrize("source,typo,fixed,identifier", FUZZY_CASES)
def test_fuzzy_resolves_misspelled_names_in_the_sources_that_match_them(
    local_sources, source, typo, fixed, identifier
):
    names = [typo, "Fakeosaurus inventus"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = taxodist.taxo_resolve(names, source=source, progress=False, fuzzy=True)
    assert list(res["status"]) == ["resolved", "unresolved"]
    assert res["input"][0] == typo
    assert res["id"][0] == identifier
    assert res["resolved_name"][0] == fixed
    assert list(res.fuzzy["input"]) == [typo]
    assert list(res.fuzzy["matched"]) == [fixed]
    assert 1 <= res.fuzzy["distance"][0] <= 2
    # Without fuzzy, the misspelled name is unknown; with a smaller distance
    # the match is refused.
    plain = taxodist.taxo_resolve(names, source=source, progress=False)
    assert list(plain["status"]) == ["unresolved", "unresolved"]
    assert plain.fuzzy is None
    strict = taxodist.taxo_resolve(
        names, source=source, progress=False, fuzzy=True, max_distance=0
    )
    assert list(strict["status"]) == ["unresolved", "unresolved"]
    assert len(strict.fuzzy) == 0
    assert list(strict.fuzzy.columns) == ["input", "matched", "distance"]


def test_fuzzy_matching_leaves_exact_names_alone_and_validates_its_arguments(
    local_sources, capsys
):
    res = taxodist.taxo_resolve(
        ["Homo sapiem", "gbif:2436436"], source="gbif", progress=False, fuzzy=True,
        verbose=True,
    )
    assert list(res["status"]) == ["resolved", "resolved"]
    assert len(res.fuzzy) == 1
    assert "Matched 'Homo sapiem' approximately to 'Homo sapiens'." in capsys.readouterr().err
    # A match outside the clade asked for is not a resolution.
    outside = taxodist.taxo_resolve(
        ["Homo sapiem"], source="gbif", progress=False, fuzzy=True, within="Plantae"
    )
    assert list(outside["status"]) == ["unresolved"]
    assert len(outside.fuzzy) == 0
    with pytest.raises(ValueError, match="must be TRUE or FALSE"):
        taxodist.taxo_resolve(["Homo"], fuzzy=None)
    for bad in (-1, "a", True, float("nan")):
        with pytest.raises(ValueError, match="non-negative"):
            taxodist.taxo_resolve(["Homo"], source="gbif", max_distance=bad)
    ok = taxodist.taxo_resolve(["Homo"], source="gbif", progress=False, max_distance=np.int64(1))
    assert ok.fuzzy is None
    with pytest.raises(ValueError, match="not available for the source"):
        taxodist.taxo_resolve(["Homo"], fuzzy=True)


def test_fuzzy_matching_ignores_unexpected_answers_and_matches_of_other_names(local_sources):
    routes = {
        "name=Bad%20name": '{"matchType":"NONE"}',
        "name=Far%20away": (
            '{"usageKey":1,"canonicalName":"Something else","matchType":"FUZZY",'
            '"status":"ACCEPTED","alternatives":[{"usageKey":2,"canonicalName":"Far awaay",'
            '"status":"SYNONYM","acceptedUsageKey":3,"matchType":"FUZZY"}]}'
        ),
        "name=Odd": '{"usageKey":"x","canonicalName":1}',
        "name=Lost": None,
        "name=Weird": '{"usageKey":1,"canonicalName":"Weird","alternatives":[1]}',
        "scientificnames%5B%5D=Gone": 204,
        "scientificnames%5B%5D=Odd": '[[{"AphiaID":1}]]',
        "scientificnames%5B%5D=Null": "[null]",
        "scientificnames%5B%5D=Obj": "{}",
        "scientificnames%5B%5D=Inner": "[1]",
        "scientificnames%5B%5D=Empty": "[]",
        "scientificnames%5B%5D=Broken": None,
    }

    def request(source, method, url, body=None):
        for key, answer in routes.items():
            if key in url:
                if answer is None:
                    return {"status": 500, "text": ""}
                if answer == 204:
                    return {"status": 204, "text": ""}
                return {"status": 200, "text": answer}
        return fixture_request(source, method, url, body)

    local_sources(request)
    assert sources._gbif_fuzzy("Bad name") == []
    # The match of another name is refused by distance; a synonym's match counts
    # with the accepted taxon's identifier.
    far = sources._fuzzy_candidates("gbif", ["Far away"], 2)["Far away"]
    assert [(c["id"], c["distance"]) for c in far] == [("gbif:3", 1)]
    assert sources._gbif_fuzzy("Odd") == []
    assert sources._gbif_fuzzy("Lost") is None
    assert sources._gbif_fuzzy("Weird") is None
    for source in ("worms", "irmng"):
        assert sources._aphia_fuzzy(source, "Gone") == []
        assert sources._aphia_fuzzy(source, "Odd") is None
        assert sources._aphia_fuzzy(source, "Null") == []
        assert sources._aphia_fuzzy(source, "Obj") is None
        assert sources._aphia_fuzzy(source, "Inner") is None
        assert sources._aphia_fuzzy(source, "Empty") is None
        assert sources._aphia_fuzzy(source, "Broken") is None
    assert sources._fuzzy_candidates("gbif", ["Lost"], 2)["Lost"] is None
    fetch.clear_cache()
    messages = []
    with patch.object(fetch, "_message", messages.append):
        sources._gbif_fuzzy("Bad name", verbose=True)
        sources._aphia_fuzzy("irmng", "Gone", verbose=True)
    assert any("approximately in the GBIF" in m for m in messages)
    assert any("approximately in IRMNG" in m for m in messages)


def test_edit_distance_counts_insertions_deletions_and_substitutions_ignoring_case():
    assert sources._name_distance("Homo sapiem", "homo sapiens") == 2
    assert sources._name_distance("", "ab") == 2
    assert sources._name_distance("kitten", "sitting") == 3


def test_approximate_matches_are_cached(local_sources, monkeypatch):
    first = sources._gbif_fuzzy("Homo sapiem")
    assert len(first) == 1
    second = sources._aphia_fuzzy("worms", "Delphinus delfis")
    assert len(second) >= 1
    third = sources._ott_match_names(["Quercus roburr"], approximate=True)
    assert len(third["Quercus roburr"]) >= 1
    # Exact and approximate matches of OTT are cached apart.
    assert sources._ott_match_names(["Quercus roburr"])["Quercus roburr"] == []
    monkeypatch.setattr(sources, "_source_request", failing_request)
    assert sources._gbif_fuzzy("Homo sapiem") == first
    assert sources._aphia_fuzzy("worms", "Delphinus delfis") == second
    assert sources._ott_match_names(["Quercus roburr"], approximate=True) == third


def test_taxo_checklists_lists_checklistbank_datasets(local_sources):
    found = taxodist.taxo_checklists("fungorum")
    assert list(found.columns) == ["key", "title", "alias", "version", "issued", "size",
                                   "type", "license", "doi"]
    assert "2073" in set(found["key"])
    assert found["size"].dtype == "float64"
    largest = taxodist.taxo_checklists()
    assert len(largest) >= 1
    assert (largest["size"].diff().dropna() <= 0).all()


def test_taxo_checklists_validates_its_arguments_and_the_answer(local_sources, monkeypatch):
    for bad in (["a", "b"], None.__class__, " ", 1):
        with pytest.raises(ValueError, match="query"):
            taxodist.taxo_checklists(bad)
    for bad in (0, "a", True, float("nan")):
        with pytest.raises(ValueError, match="limit"):
            taxodist.taxo_checklists(limit=bad)
    with pytest.raises(RuntimeError):
        taxodist.taxo_checklists("unknown query without fixture")
    monkeypatch.setattr(sources, "_source_get_json", lambda *a, **k: {"result": "none"})
    with pytest.raises(RuntimeError, match="did not answer"):
        taxodist.taxo_checklists()
    monkeypatch.setattr(sources, "_source_get_json", lambda *a, **k: {"result": []})
    assert len(taxodist.taxo_checklists()) == 0
    monkeypatch.setattr(sources, "_source_get_json",
                        lambda *a, **k: {"result": [{"key": 1, "size": 3}]})
    one = taxodist.taxo_checklists(limit=2.0)
    assert list(one["key"]) == ["1"]
    assert one["title"][0] is None


@pytest.mark.parametrize("source", ["col", "itis", "inat", "pbdb", "bold", "wikidata"])
def test_fuzzy_in_sources_without_approximate_matching_goes_through_gbif(
    local_sources, source
):
    res = taxodist.taxo_resolve(
        ["Homo sapiem"], source=source, progress=False, fuzzy=True, ambiguity="first"
    )
    assert list(res["status"]) == ["resolved"]
    assert res["resolved_name"][0] == "Homo sapiens"
    assert list(res.fuzzy["matched"]) == ["Homo sapiens"]
    assert list(res.fuzzy["distance"]) == [2]
    plain = taxodist.taxo_resolve(["Homo sapiem"], source=source, progress=False)
    assert list(plain["status"]) == ["unresolved"]


def test_name_correction_through_gbif_handles_failures_and_empty_proposals(
    local_sources, monkeypatch
):
    # GBIF proposes nothing: no candidates, and no error.
    none = sources._corrected_candidates("col", ["Fakeosaurus inventus"], 2)
    assert none == {"Fakeosaurus inventus": []}
    # GBIF fails: None for that name.
    monkeypatch.setattr(sources, "_fuzzy_candidates", lambda s, names, *a, **k: {n: None for n in names})
    assert sources._corrected_candidates("col", ["Homo sapiem"], 2) == {"Homo sapiem": None}
    # The source fails for the proposed name.
    proposal = [{"id": "gbif:1", "name": "Homo sapiens", "synonym": False, "distance": 1}]
    monkeypatch.setattr(sources, "_fuzzy_candidates", lambda s, names, *a, **k: {n: proposal for n in names})
    monkeypatch.setattr(sources, "_source_candidates", lambda s, names, *a, **k: {n: None for n in names})
    assert sources._corrected_candidates("col", ["Homo sapiem"], 2) == {"Homo sapiem": None}
    # Duplicated ids and nameless candidates are dropped; far names are filtered.
    rows = [
        {"id": "col:1", "name": "Homo sapiens", "synonym": False},
        {"id": "col:1", "name": "Homo sapiens", "synonym": True},
        {"id": "col:2", "name": None, "synonym": False},
        {"id": "col:3", "name": "Quite different", "synonym": False},
    ]
    monkeypatch.setattr(sources, "_source_candidates", lambda s, names, *a, **k: {n: rows for n in names})
    got = sources._corrected_candidates("col", ["Homo sapiem"], 2)["Homo sapiem"]
    assert [(c["id"], c["distance"]) for c in got] == [("col:1", 2)]


def test_fuzzy_keeps_the_closest_names_and_only_for_names_the_source_does_not_know(
    monkeypatch
):
    def rows(*items):
        return [{"id": i, "name": n, "synonym": False, "distance": d} for i, n, d in items]

    monkeypatch.setattr(sources, "_source_candidates", lambda s, names, *a, **k: {n: [] for n in names})
    monkeypatch.setattr(
        sources, "_fuzzy_candidates",
        lambda s, names, *a, **k: {n: rows(("gbif:1", "Mesa", 2), ("gbif:2", "Musa", 1),
                                           ("gbif:3", "Mas", 1)) for n in names},
    )
    monkeypatch.setattr(
        sources, "_source_lineage",
        lambda s, identifier, verbose=False: {"lineage": ["Biota", f"Taxon {identifier}"],
                                              "ranks": ["domain", "species"]},
    )
    res = taxodist.taxo_resolve(["Mus"], source="gbif", progress=False, fuzzy=True,
                                ambiguity="first")
    assert res["n_candidates"][0] == 2
    assert res["id"][0] == "gbif:2"
    assert list(res.fuzzy["distance"]) == [1]
    # A name that is known but lies outside the clade is not a misspelling.
    known = [{"id": "gbif:9", "name": "Mus", "synonym": False}]
    monkeypatch.setattr(sources, "_source_candidates", lambda s, names, *a, **k: {n: known for n in names})

    def boom(*args, **kwargs):
        raise AssertionError("fuzzy matching must not run")

    monkeypatch.setattr(sources, "_fuzzy_candidates", boom)
    outside = taxodist.taxo_resolve(["Mus"], source="gbif", progress=False, fuzzy=True,
                                    within="Plantae")
    assert list(outside["status"]) == ["unresolved"]
    assert len(outside.fuzzy) == 0


def test_clean_true_keeps_gtdb_placeholders_and_leaves_identifiers_alone_in_any_case(
    monkeypatch
):
    searched = []

    def candidates(source, names, *args, **kwargs):
        searched.extend(names)
        return {n: [] for n in names}

    monkeypatch.setattr(sources, "_source_candidates", candidates)
    res = taxodist.taxo_resolve(
        ["Escherichia coli_E", " Escherichia coli_E ", "Homo_sapiens"], source="gtdb",
        clean=True, progress=False,
    )
    cleaning = res.cleaning
    assert list(cleaning["name"]) == ["Escherichia coli_E", "Escherichia coli_E", "Homo sapiens"]
    assert cleaning["note"][0] == "GTDB placeholder kept"
    assert list(cleaning["changed"]) == [False, True, True]
    assert res["input"][0] == "Escherichia coli_E"
    assert "Escherichia coli_E" in searched and "Homo sapiens" in searched
    searched.clear()
    taxodist.taxo_resolve(["NCBI:9606"], source="ncbi", clean=True, progress=False)
    assert searched == ["NCBI:9606"]
    # Missing values are reported as in the R package.
    for bad in ([None], [float("nan")], ["a", ""]):
        with pytest.raises(ValueError, match="cannot contain missing or empty values"):
            taxodist.taxo_resolve(bad, source="gbif", progress=False)


def test_the_distance_of_an_approximate_match_is_measured_against_the_synonym_written(
    local_sources
):
    def request(source, method, url, body=None):
        if "scientificnames%5B%5D=Homo%20sapiens" in url:
            return {"status": 200, "text": (
                '[[{"AphiaID":5,"valid_AphiaID":6,"scientificname":"Homo sapien",'
                '"valid_name":"Quite another taxon","status":"unaccepted"},'
                '{"AphiaID":7,"valid_AphiaID":6,"scientificname":"Far synonym",'
                '"valid_name":"Quite another taxon","status":"unaccepted"}]]'
            )}
        return fixture_request(source, method, url, body)

    local_sources(request)
    found = sources._fuzzy_candidates("worms", ["Homo sapiens"], 2)["Homo sapiens"]
    assert [(c["id"], c["name"], c["distance"]) for c in found] == [
        ("worms:6", "Quite another taxon", 1)
    ]
    assert "matched" not in found[0]
    assert sources._aphia_fuzzy("worms", "Homo sapiens")[0]["matched"] == "Homo sapien"
