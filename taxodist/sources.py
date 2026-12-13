"""
Taxonomic sources other than The Taxonomicon.

Every source resolves names to records with the same structure as
taxo_resolve() uses for The Taxonomicon, so the resulting
``TaxodistResolution`` works with every matrix, tree, bundle, and
distinctness function. Identifiers carry a source prefix (``"ott:770309"``,
``"ncbi:9606"``) so they are never confused with Taxonomicon IDs.
"""

import functools
import itertools
import json
import math
import numbers
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
import requests

from . import _taxdump
from . import fetch as _fetch

_SOURCE_IDS = (
    "taxonomicon", "ott", "ncbi", "gbif", "col", "worms", "itis", "inat", "pbdb",
    "gtdb", "irmng", "bold", "wikidata",
)

_OTT_API = "https://api.opentreeoflife.org/v3"
_NCBI_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_OTT_VERSION_URL = "https://tree.opentreeoflife.org/about/taxonomy-version"
_GBIF_API = "https://api.gbif.org/v1"
_GBIF_BACKBONE = "d7dddbf4-2cf0-4f39-9b2a-bb099caae36c"
_COL_API = "https://api.checklistbank.org"
_WORMS_API = "https://www.marinespecies.org/rest"
_IRMNG_API = "https://www.irmng.org/rest"
_BOLD_API = "https://v4.boldsystems.org/index.php/API_Tax"
_WIKIDATA_API = "https://query.wikidata.org/sparql"
_ITIS_API ="https://services.itis.gov"
_INAT_API = "https://api.inaturalist.org/v1"
_PBDB_API = "https://paleobiodb.org/data1.2"
_GTDB_API = "https://gtdb-api.ecogenomic.org"

# Root added above the kingdoms of the sources that have none (GBIF and the
# Catalogue of Life), so every lineage of one source is connected.
_SYNTHETIC_ROOT = "Biota"

#: NCBI E-utilities API key (equivalent of the R option
#: ``taxodist.ncbi_api_key``). When None, the ``NCBI_API_KEY`` environment
#: variable is used. With a key, NCBI allows ten requests per second instead
#: of three.
NCBI_API_KEY = None

#: ChecklistBank dataset (release) key of the Catalogue of Life (equivalent of
#: the R option ``taxodist.col_dataset``). The ``TAXODIST_COL_DATASET``
#: environment variable, when set, takes precedence (as in R and Julia); when
#: neither is set, ``"3LR"`` (the latest release) is used. Set it, for example, to ``"317052"`` to pin a release.
COL_DATASET = None

#: Path of an NCBI taxdump (equivalent of the R option
#: ``taxodist.ncbi_taxdump``): a directory with ``nodes.dmp`` and
#: ``names.dmp`` (``merged.dmp`` is optional), or a ``taxdump.tar.gz`` /
#: ``taxdump.zip`` archive. When set, ``source="ncbi"`` is answered offline
#: from it. The ``TAXODIST_NCBI_TAXDUMP`` environment variable, when set,
#: takes precedence. The default ``""`` (or None) uses the E-utilities.
NCBI_TAXDUMP = ""


def taxo_sources():
    """
    List the taxonomic sources supported by taxodist

    Describes the classifications from which taxo_resolve() can retrieve
    lineages, with their licence and preferred citation. Distances are only
    comparable within one source; use compare_sources() to compare sources.

    Returns
    -------
    pandas.DataFrame
        One row per source and columns ``id`` (the value accepted by the
        ``source`` argument of taxo_resolve()), ``name``, ``url``,
        ``id_prefix`` (prefix of the identifiers stored in resolutions),
        ``ranks`` (whether unranked clades are included), ``licence``, and
        ``citation``.

    Notes
    -----
    - ``"taxonomicon"``: The Taxonomicon (Brands 1989-present), a single
      curated classification with very deep lineages, many unranked clades,
      and extensive fossil coverage. Retrieved from its web pages.
    - ``"ott"``: the Open Tree of Life reference taxonomy (Rees and Cranston
      2017), a synthesis of NCBI, GBIF, WoRMS, IRMNG, and other taxonomies,
      retrieved from the Open Tree of Life API. Its version is recorded in
      the resolution.
    - ``"ncbi"``: the NCBI Taxonomy database (Schoch et al. 2020), covering
      organisms with sequence data, retrieved from the NCBI E-utilities.
      Requests are spaced by at least 0.4 s (NCBI allows three per
      second), or 0.12 s (ten per second) with an API key set
      in the ``NCBI_API_KEY`` environment variable or
      ``taxodist.sources.NCBI_API_KEY``. Set the ``TAXODIST_NCBI_TAXDUMP``
      environment variable or ``taxodist.sources.NCBI_TAXDUMP`` to an NCBI
      taxdump (the directory with ``nodes.dmp`` and ``names.dmp``, and
      optionally ``merged.dmp``, or ``taxdump.tar.gz`` / ``taxdump.zip`` from
      https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/) to resolve offline, with no
      network and no rate limit: the lineages are identical, and the
      source name records the date of the dump. The complete taxdump is read
      once per session, in about 15 s.
    - ``"gbif"``: the GBIF Backbone Taxonomy (GBIF Secretariat 2023), the
      taxonomy behind GBIF occurrence data, retrieved from the GBIF API.
      Names are matched exactly (case-insensitively); synonyms resolve to
      their accepted taxon. GBIF has no root above the kingdoms, so lineages
      start at a synthetic ``"Biota"`` node.
    - ``"col"``: the Catalogue of Life (Banki et al.), the consolidated
      global species checklist, retrieved from the ChecklistBank API. The
      release is recorded in the resolution; set
      ``taxodist.sources.COL_DATASET`` (or the ``TAXODIST_COL_DATASET``
      environment variable) to a release key (for example ``"317052"``) to
      pin a release instead of the latest one, or to a short name of another
      ChecklistBank dataset (``"wfo"``, ``"fungorum"``, ``"lpsn"``,
      ``"unite"``, ``"algaebase"``, ``"ioc"``, ``"clements"``, ``"mdd"``,
      ``"reptiles"``, ``"fishbase"``, ``"eschmeyer"``, ``"ictv"``, ``"osf"``,
      ``"nemys"``, ``"spiders"``, ``"ants"``, ``"odonata"``,
      ``"collembola"``, ``"forams"``, ``"ostracoda"``, ``"plecoptera"``,
      ``"mollusca"``; see taxo_checklists()). Identifiers are alphanumeric
      and must keep their ``"col:"`` prefix. Like GBIF, lineages start at a
      synthetic ``"Biota"`` node.
    - ``"worms"``: the World Register of Marine Species (WoRMS Editorial
      Board), retrieved from the WoRMS REST API. It covers marine and many
      non-marine taxa, with an authoritative classification rooted at
      ``"Biota"``. Synonyms resolve to their accepted taxon.
    - ``"itis"``: the Integrated Taxonomic Information System, the
      authoritative classification of the United States government, strong
      for North American taxa, retrieved from the ITIS Solr service. Only
      exact matches of the scientific name are considered; synonyms resolve
      to their accepted taxon. Lineages start at a synthetic ``"Biota"``
      node above the kingdoms.
    - ``"inat"``: the iNaturalist taxonomy, the classification used by the
      iNaturalist community, retrieved from the iNaturalist API. The API is
      meant for light use: requests are spaced by at least one second, as
      iNaturalist asks. Inactive taxa resolve to their replacements.
      Lineages start at a synthetic ``"Biota"`` node.
    - ``"pbdb"``: the Paleobiology Database, with extensive coverage of
      fossil and extinct taxa, retrieved from the PBDB data service. Its
      classification includes unranked clades; synonyms resolve to their
      accepted taxon. Lineages start at a synthetic ``"Biota"`` node (PBDB's
      own root, ``"Life"``, is replaced by it).
    - ``"gtdb"``: the Genome Taxonomy Database (Parks et al. 2022), the
      phylogenomic classification of Bacteria and Archaea, retrieved from the
      GTDB API. Names are matched exactly, with the first letter in upper
      case; GTDB's own suffixes are part of the name
      (``"Escherichia coli_E"``). Its search is by substring and incomplete,
      so each name is looked up as a genus, family, order, class, phylum or
      domain (names with a space, as a species). Identifiers are the GTDB
      names with their rank prefix (``"gtdb:g__Escherichia"``) and must keep
      the ``"gtdb:"`` prefix. Eukaryotes are not in GTDB. Lineages start at a
      synthetic ``"Biota"`` node.
    - ``"irmng"``: the Interim Register of Marine and Nonmarine Genera
      (Rees), a catalogue of genera, with many species, of all organisms,
      living and extinct, marine and not, retrieved from the IRMNG REST API
      (the same platform as WoRMS). It is the broadest source for genera of
      fossil and non-marine groups. Synonyms resolve to their accepted taxon.
      Lineages start at IRMNG's own root, ``"Biota"``.
    - ``"bold"``: the taxonomy of the Barcode of Life Data System
      (Ratnasingham and Hebert 2007), the taxa with DNA barcodes, retrieved
      from the BOLD taxonomy API (version 4). BOLD classifies from the phylum
      down; the division of the taxon (``"Animalia"``, ``"Plantae"``,
      ``"Fungi"``...) is added above it, without a rank, below a synthetic
      ``"Biota"`` node. The service is being replaced by a new BOLD portal,
      and may be withdrawn.
    - ``"wikidata"``: Wikidata, the free knowledge base, whose taxon items
      (scientific name, parent taxon and rank) form a very deep classification
      with many unranked clades, retrieved from the Wikidata Query Service
      (requests are spaced by at least one second). Names are matched exactly
      (the genus is capitalised); items without a parent taxon, mostly
      synonyms, are not candidates, and where a taxon has several parents the
      one with the lowest item number is followed. Identifiers are item
      numbers (``"wikidata:Q35255"``) and must keep their prefix. Lineages
      start at a synthetic ``"Biota"`` node.

    Lineages are ordered from the root of each source (``"Biota"``,
    ``"life"``, and ``"cellular organisms"`` for The Taxonomicon, the Open
    Tree Taxonomy, and NCBI, and ``"Biota"`` for the others) to the taxon.
    Clade names differ between sources: for example, animals are
    ``"Animalia"`` in The Taxonomicon, GBIF, the Catalogue of Life, and
    WoRMS, but ``"Metazoa"`` in the Open Tree and NCBI taxonomies, which
    matters for the ``within`` argument of taxo_resolve(). Only scientific
    names are matched, except in NCBI, which also matches common names.

    Identifiers of the sources other than The Taxonomicon carry a prefix
    (``"gbif:5219404"``, ``"col:4CGXP"``, ``"worms:137094"``,
    ``"itis:180092"``, ``"inat:43584"``, ``"pbdb:38613"``,
    ``"gtdb:g__Escherichia"``, ``"irmng:1206683"``, ``"bold:4523"``,
    ``"wikidata:Q35255"``). The prefix is optional for the numeric
    identifiers when ``source`` is set (not for those of Wikidata).
    """
    return pd.DataFrame({
        "id": list(_SOURCE_IDS),
        "name": [
            "The Taxonomicon", "Open Tree Taxonomy", "NCBI Taxonomy",
            "GBIF Backbone Taxonomy", "Catalogue of Life",
            "World Register of Marine Species",
            "Integrated Taxonomic Information System (ITIS)", "iNaturalist Taxonomy",
            "The Paleobiology Database", "Genome Taxonomy Database (GTDB)",
            "Interim Register of Marine and Nonmarine Genera (IRMNG)",
            "Barcode of Life Data System (BOLD)", "Wikidata",
        ],
        "url": [
            "http://taxonomicon.taxonomy.nl",
            _OTT_VERSION_URL,
            "https://www.ncbi.nlm.nih.gov/taxonomy",
            f"https://www.gbif.org/dataset/{_GBIF_BACKBONE}",
            "https://www.catalogueoflife.org",
            "https://www.marinespecies.org",
            "https://www.itis.gov",
            "https://www.inaturalist.org/taxa",
            "https://paleobiodb.org",
            "https://gtdb.ecogenomic.org",
            "https://www.irmng.org",
            "https://boldsystems.org",
            "https://www.wikidata.org",
        ],
        "id_prefix": [
            "", "ott:", "ncbi:", "gbif:", "col:", "worms:", "itis:", "inat:", "pbdb:",
            "gtdb:", "irmng:", "bold:", "wikidata:",
        ],
        "ranks": ["ranked and unranked clades"] * 3 + ["ranked taxa only"] * 5
        + ["ranked and unranked clades"] + ["ranked taxa only"] * 3
        + ["ranked and unranked clades"],
        "licence": [
            "All rights reserved; cite the source",
            "CC0 (Open Tree of Life); underlying sources keep their terms",
            "Public domain (US government work)",
            "CC BY 4.0",
            "CC BY 4.0",
            "CC BY 4.0",
            "Public domain (US government work)",
            "See the iNaturalist Terms of Use; the API is meant for light use",
            "CC BY 4.0",
            "CC BY-SA 4.0",
            "CC BY 4.0",
            "See the BOLD data use policy; cite the database and the date of retrieval",
            "CC0",
        ],
        "citation": [
            "Brands, S.J. (ed.) 1989-present. The Taxonomicon. Universal "
            "Taxonomic Services, Zwaag, The Netherlands.",
            "Rees, J.A. & Cranston, K. (2017). Automated assembly of a "
            "reference taxonomy for phylogenetic data synthesis. Biodiversity "
            "Data Journal 5: e12581.",
            "Schoch, C.L. et al. (2020). NCBI Taxonomy: a comprehensive update "
            "on curation, resources and tools. Database 2020: baaa062.",
            "GBIF Secretariat (2023). GBIF Backbone Taxonomy. Checklist "
            "dataset https://doi.org/10.15468/39omei.",
            "Banki, O. et al. Catalogue of Life. Catalogue of Life Foundation, "
            "Amsterdam, Netherlands. https://www.catalogueoflife.org (cite the "
            "release DOI recorded in the resolution).",
            "WoRMS Editorial Board. World Register of Marine Species. "
            "https://www.marinespecies.org, doi:10.14284/170.",
            "Integrated Taxonomic Information System (ITIS). "
            "https://www.itis.gov, doi:10.5066/F7KH0KBK.",
            "iNaturalist. Taxonomy. https://www.inaturalist.org/taxa (cite the "
            "date of retrieval; the taxonomy changes continually).",
            "The Paleobiology Database. https://paleobiodb.org (cite the date "
            "of retrieval and the contributors of the data used).",
            "Parks, D.H. et al. (2022). GTDB: an ongoing census of bacterial "
            "and archaeal diversity through a phylogenetically consistent, rank "
            "normalized and complete genome-based taxonomy. Nucleic Acids "
            "Research 50: D785-D794.",
            "Rees, T. (ed.) Interim Register of Marine and Nonmarine Genera "
            "(IRMNG). https://www.irmng.org, doi:10.14284/350.",
            "Ratnasingham, S. & Hebert, P.D.N. (2007). BOLD: The Barcode of "
            "Life Data System. Molecular Ecology Notes 7: 355-364.",
            "Wikidata contributors. Wikidata. https://www.wikidata.org (cite "
            "the date of retrieval; the data change continually).",
        ],
    })


def _source_choices():
    quoted = [repr(source) for source in _SOURCE_IDS]
    return ", ".join(quoted[:-1]) + f", or {quoted[-1]}"


def _match_source(source):
    """Validate a source identifier and return it."""
    if not isinstance(source, str):
        raise TypeError(f"source must be a single string, one of {_source_choices()}.")
    if source not in _SOURCE_IDS:
        raise ValueError(
            f"Unknown taxonomic source {source!r}. "
            f"Use one of {_source_choices()}; see taxo_sources()."
        )
    return source


# -- HTTP ----------------------------------------------------------------------

def _source_interval(source):
    """
    Minimum interval between requests to each source. NCBI allows at most
    three requests per second without an API key and ten with one.
    """
    interval = _fetch.MIN_INTERVAL
    if (
        isinstance(interval, bool)
        or not isinstance(interval, numbers.Real)
        or math.isnan(interval)
        or interval < 0
    ):
        interval = 0
    if source == "ncbi":
        # Slightly above NCBI's nominal limits, which it enforces strictly.
        floor = 0.12 if _ncbi_api_key() else 0.4
        interval = max(interval, floor)
    if source in ("inat", "wikidata"):
        # iNaturalist asks for about one request per second, and so does the
        # Wikidata Query Service.
        interval = max(interval, 1.0)
    return interval


def _ncbi_api_key():
    key = NCBI_API_KEY
    if key is None:
        key = os.environ.get("NCBI_API_KEY", "")
    return key if isinstance(key, str) else ""


def _taxdump_path():
    """
    The taxdump set by the environment variable, shared by the R, Python, and
    Julia implementations, or by ``NCBI_TAXDUMP``; "" when none is set.
    """
    path = os.environ.get("TAXODIST_NCBI_TAXDUMP", "")
    if not path:
        path = "" if NCBI_TAXDUMP is None else NCBI_TAXDUMP
    if not isinstance(path, str):
        raise ValueError(
            "taxodist.sources.NCBI_TAXDUMP (or TAXODIST_NCBI_TAXDUMP) must be one path."
        )
    return path


def _taxdump_active():
    return bool(_taxdump_path())


def _taxdump_index():
    """The index of the taxdump in use, loaded once per file version."""
    return _taxdump.index(_taxdump_path(), _fetch._message)


def _taxdump_candidates(names):
    return _taxdump.candidates(_taxdump_index(), names)


def _taxdump_lineage(identifier):
    """Lineage record of ``"ncbi:<n>"`` from the taxdump; None when unknown."""
    index = _taxdump_index()
    rows = _taxdump.lineage_rows(index, re.sub(r"^ncbi:", "", identifier))
    if rows is None or any(index["sci"][row] is None for row in rows):
        return None
    return _lineage_with_ranks(
        [index["sci"][row] for row in rows], [index["rank"][row] for row in rows]
    )


def _taxdump_about():
    return {
        "name": f"NCBI Taxonomy (taxdump {_taxdump_index()['date']})",
        "url": "https://www.ncbi.nlm.nih.gov/taxonomy",
    }


def _source_request(source, method, url, body=None):
    """
    Perform one request and return ``{"status": int, "text": str}``. The
    status is None (and the text None) when the request failed without a
    response. Network errors, server errors (5xx), and refused requests (HTTP
    429) are retried after a pause; other client errors (4xx) are not.
    """
    _fetch._throttle(source, _source_interval(source))
    kwargs = {"timeout": 30}
    if body is not None:
        kwargs["data"] = json.dumps(body).encode("utf-8")
        kwargs["headers"] = {"Content-Type": "application/json"}
    tries = _fetch._max_tries()
    response = None
    for attempt in range(1, tries + 1):
        try:
            response = _fetch._http_session.request(method, url, **kwargs)
        except requests.exceptions.RequestException:
            response = None
        else:
            # Refused requests (HTTP 429) are retried like server errors;
            # other client errors are final.
            if response.status_code < 500 and response.status_code != 429:
                break
        if attempt < tries:
            _fetch._sleep(min(2 ** (attempt - 1), 5))
    if response is None:
        return {"status": None, "text": None}
    return {
        "status": int(response.status_code),
        "text": response.content.decode("utf-8", errors="replace"),
    }


def _parse_json(text):
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _response_json(res):
    return _parse_json(res["text"]) if res["status"] == 200 else None


# A response of an unexpected shape (wrong type, a missing required field) is
# a failed request, like an unreachable service: the candidates or lineage
# functions return None (status "retrieval_error") and never raise. A missing
# optional rank is a missing rank (None), not an error.

class _Malformed(Exception):
    """A source answered with JSON (or XML) of an unexpected shape."""


def _tolerant(function):
    """Return None when ``function`` meets a malformed response."""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (_Malformed, KeyError, TypeError, AttributeError, IndexError):
            return None
    return wrapper


def _dict(value):
    if not isinstance(value, dict):
        raise _Malformed("expected an object")
    return value


def _list(value):
    if value is None:
        return []
    if not isinstance(value, list):
        raise _Malformed("expected an array")
    return value


def _name(value):
    """A required name: a non-blank string."""
    if not isinstance(value, str) or not value.strip():
        raise _Malformed("expected a name")
    return value


def _ident(value):
    """A required identifier: a non-blank string or an integer, as a string."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise _Malformed("expected an identifier")
    return str(_name(value) if isinstance(value, str) else value)


def _required_list(value):
    """A required array (unlike _list(), a missing value is malformed)."""
    if not isinstance(value, list):
        raise _Malformed("expected an array")
    return value


def _rank(value):
    """An optional rank: None or a string."""
    if value is not None and not isinstance(value, str):
        raise _Malformed("expected a rank")
    return value


def _normalize_source_rank(rank):
    """
    Rank label as used by The Taxonomicon: capitalised, with unranked nodes
    (other than explicit clades) as None. Accepts one rank or a list.
    """
    if isinstance(rank, (list, tuple)):
        return [_normalize_source_rank(value) for value in rank]
    if rank is None:
        return None
    rank = _fetch._trimws(str(rank).lower())
    if rank in (
        "", "no rank", "no rank - terminal", "cellular root", "acellular root",
        "unranked",
    ):
        return None
    return rank[0].upper() + rank[1:]


def _cache():
    return _fetch._taxodist_cache


# -- Open Tree Taxonomy --------------------------------------------------------

def _ott_about():
    """
    Name and URL of the Open Tree Taxonomy served by the API, e.g.
    "Open Tree Taxonomy 3.7 (ott3.7draft3)".
    """
    cached = _cache().get("src_ott_about")
    if cached is not None:
        return dict(cached)
    res = _source_request("ott", "POST", f"{_OTT_API}/taxonomy/about", body={})
    data = _response_json(res)
    if not isinstance(data, dict):
        return {"name": "Open Tree Taxonomy", "url": _OTT_VERSION_URL}
    about = {
        "name": f"Open Tree Taxonomy {data.get('version')} ({data.get('source')})",
        "url": data.get("weburl") or _OTT_VERSION_URL,
    }
    _cache()["src_ott_about"] = dict(about)
    return about


def _ott_match_names(names, verbose=False, approximate=False):
    """
    Candidates for each name: a list of ``{"id", "name", "synonym"}``
    dictionaries, an empty list when the name is unknown, or None when the
    request failed. Names are sent in batches of 250. With ``approximate``,\n    the service also matches misspelled names.
    """
    out = {name: None for name in names}
    todo = []
    prefix = "src_ott_approx_" if approximate else "src_ott_match_"
    for name in names:
        cached = _cache().get(f"{prefix}{name.lower()}")
        if cached is None:
            todo.append(name)
        else:
            out[name] = [dict(candidate) for candidate in cached]
    for start in range(0, len(todo), 250):
        batch = todo[start:start + 250]
        if verbose:
            plural = "" if len(batch) == 1 else "s"
            _fetch._message(f"Matching {len(batch)} name{plural} in the Open Tree Taxonomy...")
        res = _source_request(
            "ott", "POST", f"{_OTT_API}/tnrs/match_names",
            body={"names": batch, "do_approximate_matching": approximate},
        )
        parsed = _ott_parse_matches(_response_json(res), batch)
        if parsed is None:
            continue
        for name, candidates in parsed.items():
            _cache()[f"{prefix}{name.lower()}"] = [dict(c) for c in candidates]
            out[name] = candidates
    return out


@_tolerant
def _ott_parse_matches(data, batch):
    """Candidates of every name of a batch from a match_names response."""
    by_query = {}
    for result in _list(_dict(data).get("results")):
        by_query[_name(_dict(result).get("name")).lower()] = _list(result.get("matches"))
    parsed = {}
    for name in batch:
        parsed[name] = [
            {
                "id": f"ott:{_ident(_dict(_dict(match).get('taxon')).get('ott_id'))}",
                "name": _name(match["taxon"].get("name")),
                "synonym": match.get("is_synonym") is True,
            }
            for match in by_query.get(name.lower(), [])
        ]
    return parsed


@_tolerant
def _ott_lineage(identifier, verbose=False):
    """
    Lineage of an OTT taxon from the root ("life") to the taxon, as
    ``{"lineage": [...], "ranks": [...]}``; None when it cannot be retrieved.
    """
    number = re.sub(r"^ott:", "", identifier)
    key = f"src_ott_lin_{number}"
    cached = _cache().get(key)
    if cached is not None:
        return _copy_record(cached)
    if verbose:
        _fetch._message(f"Retrieving lineage of ott:{number}...")
    res = _source_request(
        "ott", "POST", f"{_OTT_API}/taxonomy/taxon_info",
        body={"ott_id": int(number), "include_lineage": True},
    )
    data = _dict(_response_json(res))
    ancestors = [_dict(node) for node in reversed(_list(data.get("lineage")))]
    record = {
        "lineage": [_name(node.get("name")) for node in ancestors]
        + [_name(data.get("name"))],
        "ranks": _normalize_source_rank(
            [_rank(node.get("rank")) for node in ancestors] + [_rank(data.get("rank"))]
        ),
    }
    _cache()[key] = _copy_record(record)
    return record


def _copy_record(record):
    return {"lineage": list(record["lineage"]), "ranks": list(record["ranks"])}


# -- NCBI Taxonomy -------------------------------------------------------------

def _ncbi_url(endpoint, query):
    """E-utilities URL with ``tool=taxodist`` and the API key, if any."""
    query = dict(query)
    query["tool"] = "taxodist"
    key = _ncbi_api_key()
    if key:
        query["api_key"] = key
    encoded = "&".join(
        f"{name}={urllib.parse.quote(str(value), safe='')}"
        for name, value in query.items()
    )
    return f"{_NCBI_EUTILS}/{endpoint}?{encoded}"


@_tolerant
def _ncbi_search(name, verbose=False):
    """
    NCBI identifiers matching a name: by scientific name, then by any name
    (synonyms, common names). An empty list when unknown; None on failure.
    """
    key = f"src_ncbi_search_{name.lower()}"
    if key in _cache():
        return list(_cache()[key])
    if verbose:
        _fetch._message(f"Searching NCBI Taxonomy for {name}...")
    for field in ("Scientific Name", "All Names"):
        term = '"' + name.replace('"', "") + f'"[{field}]'
        res = _source_request(
            "ncbi", "GET",
            _ncbi_url("esearch.fcgi", {
                "db": "taxonomy", "term": term, "retmode": "json", "retmax": "50",
            }),
        )
        data = _dict(_response_json(res))
        ids = [_ident(i) for i in _list(_dict(data.get("esearchresult")).get("idlist"))]
        if ids:
            ids = [f"ncbi:{identifier}" for identifier in ids]
            _cache()[key] = list(ids)
            return ids
    _cache()[key] = []
    return []


def _ncbi_fetch(ids, verbose=False):
    """Retrieve and cache the lineages of NCBI taxa, in batches of 200."""
    numbers_ = list(dict.fromkeys(re.sub(r"^ncbi:", "", i) for i in ids))
    todo = [n for n in numbers_ if f"src_ncbi_lin_{n}" not in _cache()]
    for start in range(0, len(todo), 200):
        batch = todo[start:start + 200]
        if verbose:
            plural = "" if len(batch) == 1 else "s"
            _fetch._message(f"Retrieving {len(batch)} lineage{plural} from NCBI Taxonomy...")
        res = _source_request(
            "ncbi", "GET",
            _ncbi_url("efetch.fcgi", {
                "db": "taxonomy", "id": ",".join(batch), "retmode": "xml",
            }),
        )
        if res["status"] != 200:
            continue
        _ncbi_parse_taxa(res["text"])


def _xml_text(element, path):
    node = element.find(path)
    return None if node is None else (node.text or "")


def _ncbi_parse_taxa(text):
    """Parse an efetch TaxaSet and cache the lineage of every taxon in it."""
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, TypeError):
        return None
    if root.tag != "TaxaSet":
        return None
    for taxon in root.findall("./Taxon"):
        identifier = _xml_text(taxon, "./TaxId")
        ancestors = taxon.findall("./LineageEx/Taxon")
        names = [_xml_text(node, "./ScientificName") for node in ancestors]
        names.append(_xml_text(taxon, "./ScientificName"))
        # A taxon without an identifier or with an unnamed node is a failed
        # retrieval: nothing is cached for it.
        if not (identifier or "").strip() or any(not (n or "").strip() for n in names):
            continue
        record = {
            "lineage": names,
            "ranks": _normalize_source_rank(
                [_xml_text(node, "./Rank") for node in ancestors]
                + [_xml_text(taxon, "./Rank")]
            ),
        }
        _cache()[f"src_ncbi_lin_{identifier}"] = _copy_record(record)
        # A merged identifier answers with the taxon it was merged into.
        for old in taxon.findall("./AkaTaxIds/TaxId"):
            _cache()[f"src_ncbi_lin_{old.text or ''}"] = _copy_record(record)
    return None


def _ncbi_lineage(identifier, verbose=False):
    number = re.sub(r"^ncbi:", "", identifier)
    key = f"src_ncbi_lin_{number}"
    if key not in _cache():
        _ncbi_fetch([number], verbose=verbose)
    cached = _cache().get(key)
    return None if cached is None else _copy_record(cached)


# -- Shared helpers of the REST sources ----------------------------------------

def _or_else(value, default):
    return default if value is None else value


def _query_string(query):
    """Query string with encoded values."""
    return "&".join(
        f"{name}={urllib.parse.quote(value, safe='')}" for name, value in query.items()
    )


def _source_get_json(source, url):
    """GET request answered with parsed JSON; None when the request failed."""
    return _response_json(_source_request(source, "GET", url))


def _candidate_list(ids, names, synonyms):
    """
    Candidates of a name as the list used by ``_resolve_external_name()``:
    accepted records first, and one record per identifier (the first).
    """
    order = sorted(range(len(ids)), key=lambda k: synonyms[k])
    out = []
    seen = set()
    for k in order:
        if ids[k] not in seen:
            seen.add(ids[k])
            out.append({"id": ids[k], "name": names[k], "synonym": synonyms[k]})
    return out


def _lineage_with_ranks(nodes, ranks, root=False):
    """Lineage record, below the synthetic root when requested."""
    if root:
        nodes = [_SYNTHETIC_ROOT] + list(nodes)
        ranks = [None] + list(ranks)
    return {"lineage": list(nodes), "ranks": _normalize_source_rank(list(ranks))}


def _cached_candidates(key):
    cached = _cache().get(key)
    return None if cached is None else [dict(c) for c in cached]


def _store_candidates(key, candidates):
    _cache()[key] = [dict(c) for c in candidates]
    return candidates


# -- GBIF Backbone Taxonomy ----------------------------------------------------

@_tolerant
def _gbif_info(key):
    """Name and rank of a GBIF taxon; a synonym answers with its accepted taxon."""
    cache_key = f"src_gbif_info_{key}"
    cached = _cache().get(cache_key)
    if cached is not None:
        return dict(cached)
    data = _dict(_source_get_json("gbif", f"{_GBIF_API}/species/{key}"))
    name = _name(data.get("canonicalName"))
    if data.get("acceptedKey") is not None:
        return _gbif_info(_ident(data["acceptedKey"]))
    info = {"key": str(key), "name": name, "rank": _rank(data.get("rank"))}
    _cache()[cache_key] = dict(info)
    return info


@_tolerant
def _gbif_candidates(name, verbose=False):
    cache_key = f"src_gbif_cand_{name.lower()}"
    cached = _cached_candidates(cache_key)
    if cached is not None:
        return cached
    if verbose:
        _fetch._message(f"Searching the GBIF Backbone for {name}...")
    data = _source_get_json("gbif", f"{_GBIF_API}/species?" + _query_string({
        "name": name, "datasetKey": _GBIF_BACKBONE, "limit": "100",
    }))
    rows = [_dict(row) for row in _list(_dict(data).get("results"))]
    ids = [
        _ident(row["key"] if row.get("acceptedKey") is None else row["acceptedKey"])
        for row in rows
    ]
    synonyms = [row.get("taxonomicStatus") != "ACCEPTED" for row in rows]
    candidates = _candidate_list(ids, ids, synonyms)
    for candidate in candidates:
        info = _gbif_info(candidate["id"])
        # A candidate whose name cannot be retrieved has no name.
        candidate["name"] = None if info is None else info["name"]
        candidate["id"] = f"gbif:{candidate['id']}"
    return _store_candidates(cache_key, candidates)


@_tolerant
def _gbif_lineage(identifier, verbose=False):
    key = re.sub(r"^gbif:", "", identifier)
    cache_key = f"src_gbif_lin_{key}"
    cached = _cache().get(cache_key)
    if cached is not None:
        return _copy_record(cached)
    if verbose:
        _fetch._message(f"Retrieving lineage of gbif:{key}...")
    info = _gbif_info(key)
    if info is None:
        return None
    parents = _source_get_json("gbif", f"{_GBIF_API}/species/{info['key']}/parents")
    if not isinstance(parents, list):
        return None
    parents = [_dict(p) for p in parents]
    record = _lineage_with_ranks(
        [_name(p.get("canonicalName")) for p in parents] + [info["name"]],
        [_rank(p.get("rank")) for p in parents] + [info["rank"]],
        root=True,
    )
    _cache()[cache_key] = _copy_record(record)
    return record


def _gbif_about():
    """Name and URL of the GBIF backbone; its version label is the publication date."""
    cached = _cache().get("src_gbif_about")
    if cached is not None:
        return dict(cached)
    data = _source_get_json("gbif", f"{_GBIF_API}/dataset/{_GBIF_BACKBONE}")
    about = {
        "name": "GBIF Backbone Taxonomy",
        "url": f"https://www.gbif.org/dataset/{_GBIF_BACKBONE}",
    }
    if isinstance(data, dict) and isinstance(data.get("pubDate"), str):
        about["name"] = f"GBIF Backbone Taxonomy ({data['pubDate'][:10]})"
    _cache()["src_gbif_about"] = dict(about)
    return about


# -- Catalogue of Life (ChecklistBank) -----------------------------------------

# Short names of well-known ChecklistBank datasets, accepted wherever a dataset
# key is: the World Flora Online Plant List, Species Fungorum Plus, the List of
# Prokaryotic names with Standing in Nomenclature, UNITE (DNA-based fungal
# species) and AlgaeBase (2021 release).
_COL_ALIASES = {"wfo": "2004", "fungorum": "2073", "lpsn": "2015",
                "unite": "30477", "algaebase": "304756", "ioc": "2036",
                "clements": "2013", "mdd": "9802", "reptiles": "1008",
                "fishbase": "1010", "eschmeyer": "316854", "ictv": "1014",
                "osf": "1021", "nemys": "2302", "spiders": "56185",
                "ants": "54937", "odonata": "1020", "collembola": "316842",
                "forams": "1157", "ostracoda": "1175", "plecoptera": "1065",
                "mollusca": "1130"}


def _col_dataset():
    """ChecklistBank dataset key of the Catalogue of Life release to query."""
    # The environment variable TAXODIST_COL_DATASET is shared by the R,
    # Python, and Julia implementations; the module variable applies when it
    # is not set.
    dataset = os.environ.get("TAXODIST_COL_DATASET", "")
    if not dataset:
        dataset = "3LR" if COL_DATASET is None else COL_DATASET
    if not isinstance(dataset, str) or re.fullmatch(r"[A-Za-z0-9]+", dataset) is None:
        raise ValueError(
            "taxodist.sources.COL_DATASET (or TAXODIST_COL_DATASET) must be "
            "one ChecklistBank dataset key."
        )
    return _COL_ALIASES.get(dataset.lower(), dataset)


_COL_ACCEPTED_STATUS = ("accepted", "provisionally accepted")


def _col_lineage_from(classification, usage):
    """
    Lineage from a ChecklistBank classification (ancestors, the entry of the
    usage itself last, which is dropped) and the usage.
    """
    if not isinstance(classification, list):
        raise _Malformed("expected an array")
    ancestors = [
        _dict(node) for node in classification
        if _dict(node).get("id") != usage.get("id")
    ]
    nodes = [_name(node.get("name")) for node in ancestors]
    ranks = [_rank(node.get("rank")) for node in ancestors]
    if usage.get("status") in _COL_ACCEPTED_STATUS:
        usage_name = _dict(usage.get("name"))
        nodes.append(_name(usage_name.get("scientificName")))
        ranks.append(_rank(usage_name.get("rank")))
    return _lineage_with_ranks(nodes, ranks, root=True)


def _col_candidates(name, verbose=False):
    return _col_candidates_for(name, _col_dataset(), verbose)


@_tolerant
def _col_candidates_for(name, dataset, verbose):
    cache_key = f"src_col_cand_{dataset}_{name.lower()}"
    cached = _cached_candidates(cache_key)
    if cached is not None:
        return cached
    if verbose:
        _fetch._message(f"Searching the Catalogue of Life for {name}...")
    data = _source_get_json(
        "col",
        f"{_COL_API}/dataset/{dataset}/nameusage/search?" + _query_string({
            "q": name, "content": "SCIENTIFIC_NAME", "type": "EXACT", "limit": "100",
        }),
    )
    rows = [_dict(row) for row in _list(_dict(data).get("result"))]
    usages = [_dict(row.get("usage")) for row in rows]
    accepted = [usage.get("status") in _COL_ACCEPTED_STATUS for usage in usages]
    # A synonym is represented by the accepted taxon it points to.
    ids = [
        _ident(usage.get("id") if flag else usage.get("parentId"))
        for usage, flag in zip(usages, accepted)
    ]
    lineages = [
        _col_lineage_from(row.get("classification"), usage)
        for row, usage in zip(rows, usages)
    ]
    names = [record["lineage"][-1] for record in lineages]
    candidates = _candidate_list(ids, names, [not flag for flag in accepted])
    for identifier, record in zip(ids, lineages):
        _cache()[f"src_col_lin_{dataset}_{identifier}"] = _copy_record(record)
    for candidate in candidates:
        candidate["id"] = f"col:{candidate['id']}"
    return _store_candidates(cache_key, candidates)


def _col_lineage(identifier, verbose=False):
    return _col_lineage_for(identifier, _col_dataset(), verbose)


@_tolerant
def _col_lineage_for(identifier, dataset, verbose):
    number = re.sub(r"^col:", "", identifier)
    cache_key = f"src_col_lin_{dataset}_{number}"
    cached = _cache().get(cache_key)
    if cached is not None:
        return _copy_record(cached)
    if verbose:
        _fetch._message(f"Retrieving lineage of col:{number}...")
    base = f"{_COL_API}/dataset/{dataset}/taxon/{number}"
    usage = _source_get_json("col", base)
    classification = _source_get_json("col", f"{base}/classification")
    if classification is None:
        return None
    usage = _dict(usage)
    _dict(usage.get("name"))
    record = _col_lineage_from(classification, usage)
    _cache()[cache_key] = _copy_record(record)
    return record


def _col_about():
    """Title, version, and DOI of the dataset (release) queried."""
    dataset = _col_dataset()
    cache_key = f"src_col_about_{dataset}"
    cached = _cache().get(cache_key)
    if cached is not None:
        return dict(cached)
    data = _source_get_json("col", f"{_COL_API}/dataset/{dataset}")
    about = {"name": "Catalogue of Life", "url": "https://www.catalogueoflife.org"}
    if isinstance(data, dict):
        if isinstance(data.get("title"), str):
            version = data.get("version")
            version = version if isinstance(version, (str, int, float)) else ""
            about["name"] = f"{data['title']} {version}".strip()
        if isinstance(data.get("doi"), str):
            about["url"] = f"https://doi.org/{data['doi']}"
    _cache()[cache_key] = dict(about)
    return about


def taxo_checklists(query=None, limit=20):
    """
    Search the checklists of ChecklistBank.

    ``taxo_resolve()`` with ``source="col"`` is not limited to the Catalogue
    of Life: ChecklistBank, which serves it, holds hundreds of other taxonomic
    checklists, among them the World Flora Online Plant List, Species Fungorum
    (fungi) and the List of Prokaryotic names with Standing in Nomenclature.
    ``taxo_checklists()`` finds them; set ``taxodist.sources.COL_DATASET`` (or
    the environment variable ``TAXODIST_COL_DATASET``) to the ``key`` of one
    to resolve names in it. Some have a short name that works in place of the
    key (case-insensitive): ``"wfo"`` (World Flora Online Plant List),
    ``"fungorum"`` (Species Fungorum Plus), ``"lpsn"`` (prokaryotes),
    ``"unite"`` (DNA-based fungal species hypotheses, CC BY),
    ``"algaebase"`` (AlgaeBase, 2021 release, CC BY-NC), ``"ioc"`` (IOC World
    Bird List), ``"clements"`` (eBird/Clements checklist), ``"mdd"`` (Mammal
    Diversity Database), ``"reptiles"`` (Reptile Database), ``"fishbase"``,
    ``"eschmeyer"`` (Catalog of Fishes), ``"ictv"`` (virus species),
    ``"osf"`` (Orthoptera Species File), ``"nemys"`` (nematodes) and
    ``"spiders"`` (World Spider Catalog), ``"ants"`` (AntCat), ``"odonata"``,
    ``"collembola"``, ``"forams"``, ``"ostracoda"``, ``"plecoptera"`` and
    ``"mollusca"`` (MolluscaBase).

    Parameters
    ----------
    query : str or None
        Text to look for in the title and description of the checklists, or
        None for the largest ones.
    limit : int
        Maximum number of checklists to return.

    Returns
    -------
    pandas.DataFrame
        One row per checklist with columns ``key``, ``title``, ``alias``,
        ``version``, ``issued``, ``size`` (number of names), ``type``,
        ``license`` and ``doi`` (None, or NaN for ``size``, when missing).
    """
    if query is not None and (not isinstance(query, str) or not query.strip()):
        raise ValueError("query must be None or one non-empty string")
    if (isinstance(limit, (bool, np.bool_))
            or not isinstance(limit, (int, float, np.integer, np.floating))
            or np.isnan(limit) or limit < 1):
        raise ValueError("limit must be one positive number")
    params = {"limit": str(int(limit))}
    if query is None:
        params.update({"sortBy": "size", "reverse": "true"})
    else:
        params["q"] = query.strip()
    data = _source_get_json("col", f"{_COL_API}/dataset?" + _query_string(params))
    rows = data.get("result") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise RuntimeError("ChecklistBank did not answer with a list of checklists.")

    def field(name, convert=str):
        return [
            None if row.get(name) is None else convert(row[name]) for row in rows
        ]

    frame = pd.DataFrame({
        name: pd.Series(field(name), dtype="object")
        for name in ("key", "title", "alias", "version", "issued")
    })
    frame["size"] = pd.Series(field("size", float), dtype="float64")
    for name in ("type", "license", "doi"):
        frame[name] = pd.Series(field(name), dtype="object")
    return frame


# -- World Register of Marine Species and IRMNG --------------------------------
#
# WoRMS and the Interim Register of Marine and Nonmarine Genera (IRMNG) run on
# the same Aphia platform: the same REST API, with the names of the
# identifier fields and of the classification service changed.

_APHIA = {
    "worms": {
        "api": _WORMS_API, "label": "WoRMS", "id": "AphiaID",
        "valid": "valid_AphiaID", "classification": "AphiaClassificationByAphiaID",
    },
    "irmng": {
        "api": _IRMNG_API, "label": "IRMNG", "id": "IRMNG_ID",
        "valid": "valid_IRMNG_ID", "classification": "AphiaClassificationByIRMNG_ID",
    },
}


@_tolerant
def _aphia_candidates(source, name, verbose=False):
    aphia = _APHIA[source]
    cache_key = f"src_{source}_cand_{name.lower()}"
    cached = _cached_candidates(cache_key)
    if cached is not None:
        return cached
    if verbose:
        _fetch._message(f"Searching {aphia['label']} for {name}...")
    res = _source_request(
        source, "GET",
        f"{aphia['api']}/AphiaRecordsByName/{urllib.parse.quote(name, safe='')}"
        "?like=false&marine_only=false",
    )
    # Aphia answers an unknown name with 204 (no content).
    if res["status"] == 204:
        rows = []
    else:
        rows = _response_json(res)
    if not isinstance(rows, list):
        return None
    return _store_candidates(cache_key, _aphia_frame(source, rows))


def _aphia_frame(source, rows):
    """Candidates of Aphia records (None when they have an unexpected shape)."""
    aphia = _APHIA[source]
    rows = [_dict(row) for row in rows]
    ids = [
        _ident(row[aphia["id"]] if row.get(aphia["valid"]) is None else row[aphia["valid"]])
        for row in rows
    ]
    names = [
        _name(row["scientificname"] if row.get("valid_name") is None else row["valid_name"])
        for row in rows
    ]
    synonyms = [row.get("status") != "accepted" for row in rows]
    candidates = _candidate_list(ids, names, synonyms)
    for candidate in candidates:
        candidate["id"] = f"{source}:{candidate['id']}"
    return candidates


@_tolerant
def _aphia_lineage(source, identifier, verbose=False):
    aphia = _APHIA[source]
    number = re.sub(rf"^{source}:", "", identifier)
    cache_key = f"src_{source}_lin_{number}"
    cached = _cache().get(cache_key)
    if cached is not None:
        return _copy_record(cached)
    if verbose:
        _fetch._message(f"Retrieving lineage of {source}:{number}...")
    data = _source_get_json(source, f"{aphia['api']}/{aphia['classification']}/{number}")
    nodes = []
    ranks = []
    # The classification is nested: every node holds its child.
    node = _dict(data)
    while node is not None:
        node = _dict(node)
        nodes.append(_name(node.get("scientificname")))
        ranks.append(_rank(node.get("rank")))
        node = node.get("child")
    record = _lineage_with_ranks(nodes, ranks)
    _cache()[cache_key] = _copy_record(record)
    return record


def _worms_candidates(name, verbose=False):
    return _aphia_candidates("worms", name, verbose)


def _worms_lineage(identifier, verbose=False):
    return _aphia_lineage("worms", identifier, verbose)


def _irmng_candidates(name, verbose=False):
    return _aphia_candidates("irmng", name, verbose)


def _irmng_lineage(identifier, verbose=False):
    return _aphia_lineage("irmng", identifier, verbose)


# -- Integrated Taxonomic Information System ----------------------------------

def _itis_url(query, fields):
    """
    Query to the Solr service of ITIS, which matches whole names (the web
    service matches by prefix and answers megabytes for a genus such as Mus).
    """
    return f"{_ITIS_API}/?" + _query_string(
        {"wt": "json", "rows": "100", "fl": fields, "q": query}
    )


def _itis_docs(data):
    """The documents of a Solr answer; a body without them is malformed."""
    return _required_list(_dict(_dict(data).get("response")).get("docs"))


@_tolerant
def _itis_candidates(name, verbose=False):
    cache_key = f"src_itis_cand_{name.lower()}"
    cached = _cached_candidates(cache_key)
    if cached is not None:
        return cached
    if verbose:
        _fetch._message(f"Searching ITIS for {name}...")
    data = _source_get_json("itis", _itis_url(
        'nameWOInd:"' + name.replace('"', "") + '"', "tsn,nameWInd,usage,acceptedTSN"
    ))
    rows = [_dict(row) for row in _itis_docs(data)]
    # A synonym carries the TSN of its accepted taxon.
    accepted = [row.get("acceptedTSN") for row in rows]
    ids = [
        _ident(row.get("tsn") if value is None else _required_list(value)[0])
        for row, value in zip(rows, accepted)
    ]
    names = [_name(row.get("nameWInd")) for row in rows]
    candidates = _candidate_list(ids, names, [value is not None for value in accepted])
    for candidate in candidates:
        candidate["id"] = f"itis:{candidate['id']}"
    return _store_candidates(cache_key, candidates)


@_tolerant
def _itis_lineage(identifier, verbose=False):
    tsn = re.sub(r"^itis:", "", identifier)
    cache_key = f"src_itis_lin_{tsn}"
    cached = _cache().get(cache_key)
    if cached is not None:
        return _copy_record(cached)
    if verbose:
        _fetch._message(f"Retrieving lineage of itis:{tsn}...")
    data = _source_get_json("itis", _itis_url(f"tsn:{tsn}", "tsn,hierarchySoFarWRanks"))
    # "180092:$Kingdom:Animalia$...$Species:Homo sapiens$": ranked names from
    # the kingdom to the taxon.
    path = _dict(_itis_docs(data)[0]).get("hierarchySoFarWRanks")
    if isinstance(path, list):
        path = path[0]
    if not isinstance(path, str):
        raise _Malformed("expected a path")
    nodes = re.sub(r"^[0-9]+:\$", "", path).split("$")
    if nodes[-1] == "":
        nodes.pop()
    if not nodes or any(":" not in node for node in nodes):
        raise _Malformed("unexpected path")
    record = _lineage_with_ranks(
        [_name(node.split(":", 1)[1]) for node in nodes],
        [node.split(":", 1)[0] for node in nodes],
        root=True,
    )
    _cache()[cache_key] = _copy_record(record)
    return record


# -- iNaturalist ---------------------------------------------------------------

def _inat_number(value):
    """A taxon identifier of iNaturalist (an integer), as a string."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise _Malformed("expected an identifier")
    return str(value)


@_tolerant
def _inat_candidates(name, verbose=False):
    cache_key = f"src_inat_cand_{name.lower()}"
    cached = _cached_candidates(cache_key)
    if cached is not None:
        return cached
    if verbose:
        _fetch._message(f"Searching iNaturalist for {name}...")
    data = _source_get_json(
        "inat",
        f"{_INAT_API}/taxa/autocomplete?"
        + _query_string({"q": name, "per_page": "30", "is_active": "any"}),
    )
    results = [_dict(row) for row in _required_list(_dict(data).get("results"))]
    for row in results:
        _name(row.get("name"))
    # An inactive taxon was replaced by another (split, lump, renaming) and
    # has no classification of its own: it stands for its replacement, or is
    # dropped when there is none.
    ids, names, synonyms = [], [], []
    for row in results:
        active = row.get("is_active") is True
        replacements = row.get("current_synonymous_taxon_ids")
        if not active and replacements is None:
            continue
        if not active and not _required_list(replacements):
            continue
        ids.append(_inat_number(row.get("id") if active else replacements[0]))
        names.append(row["name"])
        synonyms.append(not active)
    candidates = _candidate_list(ids, names, synonyms)
    for candidate in candidates:
        candidate["id"] = f"inat:{candidate['id']}"
    return _store_candidates(cache_key, candidates)


@_tolerant
def _inat_lineage(identifier, verbose=False):
    number = re.sub(r"^inat:", "", identifier)
    cache_key = f"src_inat_lin_{number}"
    cached = _cache().get(cache_key)
    if cached is not None:
        return _copy_record(cached)
    if verbose:
        _fetch._message(f"Retrieving lineage of inat:{number}...")
    data = _source_get_json("inat", f"{_INAT_API}/taxa/{number}")
    taxon = _dict(_required_list(_dict(data).get("results"))[0])
    name = _name(taxon.get("name"))
    ancestors = [_dict(node) for node in _list(taxon.get("ancestors"))]
    record = _lineage_with_ranks(
        [_name(node.get("name")) for node in ancestors] + [name],
        [_rank(node.get("rank")) for node in ancestors] + [_rank(taxon.get("rank"))],
        root=True,
    )
    _cache()[cache_key] = _copy_record(record)
    return record


# -- Paleobiology Database -----------------------------------------------------

def _pbdb_url(query):
    return f"{_PBDB_API}/taxa/list.json?" + _query_string({**query, "vocab": "pbdb"})


@_tolerant
def _pbdb_candidates(name, verbose=False):
    cache_key = f"src_pbdb_cand_{name.lower()}"
    cached = _cached_candidates(cache_key)
    if cached is not None:
        return cached
    if verbose:
        _fetch._message(f"Searching the Paleobiology Database for {name}...")
    data = _source_get_json("pbdb", _pbdb_url({"name": name, "rel": "exact"}))
    rows = [_dict(row) for row in _required_list(_dict(data).get("records"))]
    ids = [
        _ident(row.get("orig_no") if row.get("accepted_no") is None else row["accepted_no"])
        for row in rows
    ]
    names = [_name(row.get("taxon_name")) for row in rows]
    synonyms = [row.get("accepted_no") is not None for row in rows]
    candidates = _candidate_list(ids, names, synonyms)
    for candidate in candidates:
        candidate["id"] = f"pbdb:{candidate['id']}"
    return _store_candidates(cache_key, candidates)


@_tolerant
def _pbdb_lineage(identifier, verbose=False):
    number = re.sub(r"^pbdb:", "", identifier)
    cache_key = f"src_pbdb_lin_{number}"
    cached = _cache().get(cache_key)
    if cached is not None:
        return _copy_record(cached)
    if verbose:
        _fetch._message(f"Retrieving lineage of pbdb:{number}...")
    data = _source_get_json(
        "pbdb", _pbdb_url({"id": f"txn:{number}", "rel": "all_parents"})
    )
    # The parents are listed from the root, and end with the taxon itself.
    rows = [_dict(row) for row in _required_list(_dict(data).get("records"))]
    if not rows or rows[-1].get("orig_no") != number:
        raise _Malformed("taxon not in its parents")
    # PBDB's own root, "Life", is replaced by the synthetic root.
    if rows[0].get("taxon_name") == "Life":
        rows = rows[1:]
    ranks = [_rank(row.get("taxon_rank")) for row in rows]
    ranks = [None if rank in ("unranked clade", "informal") else rank for rank in ranks]
    record = _lineage_with_ranks(
        [_name(row.get("taxon_name")) for row in rows], ranks, root=True
    )
    _cache()[cache_key] = _copy_record(record)
    return record


# -- Genome Taxonomy Database --------------------------------------------------

# GTDB names its taxa with a rank prefix ("g__Escherichia", "s__Escherichia
# coli"), which is the identifier. Its search finds names by substring and
# cuts the answer at 100 per rank, so it cannot be trusted to list an exact
# name; the taxon is asked for directly, from the genus up (a name with a
# space is a species).
_GTDB_RANKS = {
    "d": "Domain", "p": "Phylum", "c": "Class", "o": "Order", "f": "Family",
    "g": "Genus", "s": "Species",
}


def _gtdb_partial(taxon):
    """
    Partial taxonomy of an identifier: ``(status, data)``, where ``status`` is
    the HTTP status (None when the request failed) and ``data`` the answer
    when it is valid (None otherwise).
    """
    res = _source_request(
        "gtdb", "GET",
        f"{_GTDB_API}/taxonomy/partial/{urllib.parse.quote(taxon, safe='')}",
    )
    data = _response_json(res)
    # The answer has an entry per rank, a name or null.
    valid = (
        isinstance(data, dict)
        and all(key in data for key in _GTDB_RANKS)
        and all(data[key] is None or isinstance(data[key], str) for key in _GTDB_RANKS)
    )
    return res["status"], (data if valid else None)


@_tolerant
def _gtdb_candidates(name, verbose=False):
    cache_key = f"src_gtdb_cand_{name.lower()}"
    cached = _cached_candidates(cache_key)
    if cached is not None:
        return cached
    if verbose:
        _fetch._message(f"Searching the Genome Taxonomy Database for {name}...")
    name = name[:1].upper() + name[1:]
    prefixes = ["s"] if " " in name else ["g", "f", "o", "c", "p", "d"]
    ids = []
    for prefix in prefixes:
        taxon = f"{prefix}__{name}"
        status, data = _gtdb_partial(taxon)
        # 404: the taxon is not in GTDB at this rank; anything else that is
        # not a valid answer is a failed request.
        if status == 404:
            continue
        if data is None:
            return None
        ids = [taxon]
        break
    candidates = _candidate_list([f"gtdb:{i}" for i in ids], [name] * len(ids),
                                 [False] * len(ids))
    return _store_candidates(cache_key, candidates)


@_tolerant
def _gtdb_lineage(identifier, verbose=False):
    taxon = re.sub(r"^gtdb:", "", identifier)
    cache_key = f"src_gtdb_lin_{taxon}"
    cached = _cache().get(cache_key)
    if cached is not None:
        return _copy_record(cached)
    if verbose:
        _fetch._message(f"Retrieving lineage of gtdb:{taxon}...")
    _, data = _gtdb_partial(taxon)
    if data is None:
        return None
    keys = [key for key in _GTDB_RANKS if data[key] is not None]
    nodes = [data[key] for key in keys]
    ranks = [_GTDB_RANKS[key] for key in keys]
    # The partial taxonomy of a domain, or of a taxon whose own rank it
    # leaves out, does not end with the taxon: it is added.
    own = re.sub(r"^[a-z]__", "", taxon)
    if not nodes or nodes[-1] != own:
        nodes.append(own)
        ranks.append(_GTDB_RANKS.get(taxon[:1]))
    record = _lineage_with_ranks(nodes, ranks, root=True)
    _cache()[cache_key] = _copy_record(record)
    return record


# -- Barcode of Life Data System -----------------------------------------------

# The taxonomy of BOLD, retrieved from its v4 taxonomy API. BOLD ranks its taxa
# from phylum down and gives the division (Animalia, Plantae, Fungi...) of
# every taxon, which is added below the synthetic root, without a rank.

def _bold_url(endpoint, query):
    return f"{_BOLD_API}/{endpoint}?{_query_string(query)}"


@_tolerant
def _bold_candidates(name, verbose=False):
    cache_key = f"src_bold_cand_{name.lower()}"
    cached = _cached_candidates(cache_key)
    if cached is not None:
        return cached
    if verbose:
        _fetch._message(f"Searching BOLD for {name}...")
    data = _source_get_json(
        "bold", _bold_url("TaxonSearch", {"taxName": name, "fuzzy": "false"})
    )
    rows = [_dict(row) for row in _required_list(_dict(data).get("top_matched_names"))]
    ids = [_ident(row.get("taxid")) for row in rows]
    names = [_name(row.get("taxon")) for row in rows]
    candidates = _candidate_list(
        [f"bold:{i}" for i in ids], names, [False] * len(ids)
    )
    return _store_candidates(cache_key, candidates)


@_tolerant
def _bold_lineage(identifier, verbose=False):
    number = re.sub(r"^bold:", "", identifier)
    cache_key = f"src_bold_lin_{number}"
    cached = _cache().get(cache_key)
    if cached is not None:
        return _copy_record(cached)
    if verbose:
        _fetch._message(f"Retrieving lineage of bold:{number}...")
    data = _dict(_source_get_json(
        "bold",
        _bold_url("TaxonData", {"taxId": number, "dataTypes": "basic", "includeTree": "true"}),
    ))
    # Every taxon of the tree names its parent; the tree ends at the phylum.
    nodes = []
    ranks = []
    node = data.get(number)
    division = None if node is None else _dict(node).get("tax_division")
    while node is not None:
        node = _dict(node)
        if len(nodes) >= 100:
            raise _Malformed("cycle")
        nodes.insert(0, _name(node.get("taxon")))
        ranks.insert(0, _rank(node.get("tax_rank")))
        parent = node.get("parentid")
        node = None if parent is None else data.get(_ident(parent))
    if not nodes:
        raise _Malformed("empty")
    if isinstance(division, str) and division != nodes[0]:
        nodes.insert(0, division)
        ranks.insert(0, None)
    record = _lineage_with_ranks(nodes, ranks, root=True)
    _cache()[cache_key] = _copy_record(record)
    return record


# -- Wikidata ------------------------------------------------------------------

# Taxa of Wikidata: the scientific name (P225), the parent taxon (P171) and the
# rank (P105), read with the SPARQL service. A name is a candidate when an item
# with that taxon name has a parent taxon (items without one are mostly
# synonyms).

def _wikidata_rows(query):
    """The bindings of a SPARQL query; None when the answer is not one."""
    data = _source_get_json(
        "wikidata",
        f"{_WIKIDATA_API}?" + _query_string({"format": "json", "query": query}),
    )
    try:
        bindings = data["results"]["bindings"]
    except (KeyError, TypeError):
        return None
    return bindings if isinstance(bindings, list) else None


def _wikidata_item(uri):
    return re.sub(r"^.*/", "", uri, flags=re.DOTALL)


def _item_number(item):
    return int(item[1:])


@_tolerant
def _wikidata_candidates(name, verbose=False):
    cache_key = f"src_wikidata_cand_{name.lower()}"
    cached = _cached_candidates(cache_key)
    if cached is not None:
        return cached
    if verbose:
        _fetch._message(f"Searching Wikidata for {name}...")
    # Taxon names are case-sensitive: the genus is capitalised.
    clean = re.sub(r'["\\]', "", name)
    clean = clean[:1].upper() + clean[1:]
    rows = _wikidata_rows(
        'SELECT DISTINCT ?item WHERE { ?item wdt:P225 "' + clean
        + '" . ?item wdt:P171 [] . } LIMIT 50'
    )
    if rows is None:
        return None
    ids = [
        _wikidata_item(_name(_dict(_dict(row).get("item")).get("value"))) for row in rows
    ]
    if not all(re.fullmatch(r"Q[0-9]+", i) for i in ids):
        raise _Malformed("unexpected item")
    ids.sort(key=_item_number)
    candidates = [{"id": f"wikidata:{i}", "name": clean, "synonym": False} for i in ids]
    return _store_candidates(cache_key, candidates)


def _wikidata_value(row, field):
    """A field of a binding: its value, None when the field is missing."""
    cell = row.get(field)
    if cell is None:
        return None
    value = _dict(cell).get("value")
    if not isinstance(value, str):
        raise _Malformed("expected a value")
    return value


@_tolerant
def _wikidata_lineage(identifier, verbose=False):
    item = re.sub(r"^wikidata:", "", identifier)
    if not re.fullmatch(r"Q[0-9]+", item):
        return None
    cache_key = f"src_wikidata_lin_{item}"
    cached = _cache().get(cache_key)
    if cached is not None:
        return _copy_record(cached)
    if verbose:
        _fetch._message(f"Retrieving lineage of wikidata:{item}...")
    rows = _wikidata_rows(
        "SELECT ?t ?name ?rank ?parent WHERE { wd:" + item + " wdt:P171* ?t . "
        "?t wdt:P225 ?name . "
        'OPTIONAL { ?t wdt:P105 ?r . ?r rdfs:label ?rank . FILTER(LANG(?rank) = "en") } '
        "OPTIONAL { ?t wdt:P171 ?parent } }"
    )
    if rows is None:
        return None
    rows = [_dict(row) for row in rows]
    taxa = [_wikidata_item(_wikidata_value(row, "t")) for row in rows]
    names = {}
    rank = {}
    for taxon, row in zip(taxa, rows):
        if taxon not in names:
            names[taxon] = _wikidata_value(row, "name")
            rank[taxon] = _wikidata_value(row, "rank")
    parents = [
        None if _wikidata_value(row, "parent") is None
        else _wikidata_item(_wikidata_value(row, "parent"))
        for row in rows
    ]
    if item not in names:
        raise _Malformed("taxon not in its lineage")
    # A taxon may have several parents: the lowest item number is followed.
    nodes = []
    current = item
    while current is not None and current not in nodes:
        nodes.append(current)
        up = [
            parent for taxon, parent in zip(taxa, parents)
            if taxon == current and parent in names
        ]
        current = min(up, key=_item_number) if up else None
    nodes.reverse()
    # "clade" is not a rank.
    ranks = [None if rank[n] == "clade" else rank[n] for n in nodes]
    record = _lineage_with_ranks(
        [_name(names[n]) for n in nodes], ranks, root=names[nodes[0]] != "Biota"
    )
    _cache()[cache_key] = _copy_record(record)
    return record


# -- Fuzzy matching of names ---------------------------------------------------

# Sources with a service that matches misspelled names. In the others the GBIF
# Backbone corrects the name, which the source then looks up exactly.
_FUZZY_NATIVE = ("ott", "gbif", "worms", "irmng")
_FUZZY_SOURCES = tuple(s for s in _SOURCE_IDS if s != "taxonomicon")


def _name_distance(a, b):
    """Edit distance (insertions, deletions, substitutions) ignoring case."""
    return _taxdump.name_distance(a, b)


@_tolerant
def _gbif_fuzzy(name, verbose=False):
    cache_key = f"src_gbif_fuzzy_{name.lower()}"
    cached = _cached_candidates(cache_key)
    if cached is not None:
        return cached
    if verbose:
        _fetch._message(f"Matching {name} approximately in the GBIF Backbone...")
    data = _dict(_source_get_json("gbif", f"{_GBIF_API}/species/match?" + _query_string({
        "name": name, "strict": "false", "verbose": "true",
    })))
    rows = [data] + [_dict(row) for row in _list(data.get("alternatives"))]
    rows = [
        row for row in rows
        if row.get("matchType") != "NONE" and row.get("usageKey") is not None
        and isinstance(row.get("canonicalName"), str)
    ]
    ids = [
        _ident(row["usageKey"] if row.get("acceptedUsageKey") is None else row["acceptedUsageKey"])
        for row in rows
    ]
    names = [row["canonicalName"] for row in rows]
    synonyms = [row.get("status") != "ACCEPTED" for row in rows]
    candidates = _candidate_list(ids, names, synonyms)
    for candidate in candidates:
        candidate["id"] = f"gbif:{candidate['id']}"
    return _store_candidates(cache_key, candidates)


@_tolerant
def _aphia_fuzzy(source, name, verbose=False):
    aphia = _APHIA[source]
    cache_key = f"src_{source}_fuzzy_{name.lower()}"
    cached = _cached_candidates(cache_key)
    if cached is not None:
        return cached
    if verbose:
        _fetch._message(f"Matching {name} approximately in {aphia['label']}...")
    res = _source_request(
        source, "GET",
        f"{aphia['api']}/AphiaRecordsByMatchNames?scientificnames%5B%5D="
        f"{urllib.parse.quote(name, safe='')}&marine_only=false",
    )
    # The answer has a list of records for every name asked; 204 means none.
    if res["status"] == 204:
        rows = []
    else:
        answer = _response_json(res)
        if not isinstance(answer, list) or not answer:
            return None
        rows = [] if answer[0] is None else answer[0]
    if not isinstance(rows, list):
        return None
    candidates = _aphia_frame(source, rows)
    # The match may be a synonym of the accepted name: keep the name of the
    # record, so that the distance is measured against what was written.
    records = [_dict(row) for row in rows]
    for candidate in candidates:
        own = [
            row["scientificname"] for row in records
            if f"{source}:" + _ident(
                row[aphia["id"]] if row.get(aphia["valid"]) is None else row[aphia["valid"]]
            ) == candidate["id"] and isinstance(row.get("scientificname"), str)
        ]
        candidate["matched"] = min(own, key=lambda n: _name_distance(name, n)) if own else None
    return _store_candidates(cache_key, candidates)


def _fuzzy_candidates(source, names, max_distance, verbose=False):
    """
    Candidates of misspelled names: those of the source's approximate matching
    whose name is at most ``max_distance`` edits from the name asked, which
    keeps out the matches of a higher rank or of another name altogether, each
    with its ``distance``. None for a name when the request failed.
    """
    offline = source == "ncbi" and _taxdump_active()
    if not offline and source not in _FUZZY_NATIVE:
        return _corrected_candidates(source, names, max_distance, verbose)
    if offline:
        found = dict(zip(names, _taxdump.fuzzy(_taxdump_index(), names, max_distance)))
    elif source == "ott":
        found = _ott_match_names(names, verbose=verbose, approximate=True)
    elif source == "gbif":
        found = {name: _gbif_fuzzy(name, verbose=verbose) for name in names}
    else:
        found = {name: _aphia_fuzzy(source, name, verbose=verbose) for name in names}
    out = {}
    for name in names:
        candidates = found[name]
        if candidates:
            scored = []
            for c in candidates:
                c = dict(c)
                distance = _name_distance(name, c["name"])
                matched = c.pop("matched", None)
                if matched is not None:
                    distance = min(distance, _name_distance(name, matched))
                scored.append({**c, "distance": distance})
            candidates = scored
            candidates = [c for c in candidates if c["distance"] <= max_distance]
        out[name] = candidates
    return out


def _corrected_candidates(source, names, max_distance, verbose=False):
    """
    Candidates of misspelled names in a source without approximate matching:
    the GBIF Backbone proposes names within ``max_distance`` edits and the
    source looks them up exactly. None for a name when a request failed and
    nothing was found.
    """
    proposals = _fuzzy_candidates("gbif", names, max_distance, verbose=verbose)
    out = {}
    for name in names:
        proposed = proposals[name]
        if proposed is None:
            out[name] = None
            continue
        fixed = list(dict.fromkeys(c["name"] for c in proposed))
        if not fixed:
            out[name] = []
            continue
        found = _source_candidates(source, fixed, verbose)
        succeeded = [found[n] for n in fixed if found[n] is not None]
        if not succeeded:
            out[name] = None
            continue
        seen = set()
        candidates = []
        for c in (c for group in succeeded for c in group):
            if c["id"] in seen or c["name"] is None:
                continue
            seen.add(c["id"])
            candidates.append({**c, "distance": _name_distance(name, c["name"])})
        out[name] = [c for c in candidates if c["distance"] <= max_distance]
    return out


# -- Resolution ----------------------------------------------------------------

def _source_lineage(source, identifier, verbose=False):
    if source == "ncbi" and _taxdump_active():
        return _taxdump_lineage(identifier)
    finder = {
        "ott": _ott_lineage, "ncbi": _ncbi_lineage, "gbif": _gbif_lineage,
        "col": _col_lineage, "worms": _worms_lineage, "itis": _itis_lineage,
        "inat": _inat_lineage, "pbdb": _pbdb_lineage, "gtdb": _gtdb_lineage,
        "irmng": _irmng_lineage, "bold": _bold_lineage, "wikidata": _wikidata_lineage,
    }[source]
    return finder(identifier, verbose=verbose)


def _source_id_pattern(source):
    """
    Identifiers are numeric, with an optional source prefix, except those of
    the Catalogue of Life, which are alphanumeric and always prefixed, and
    those of GTDB, which are rank-prefixed names and always prefixed.
    """
    if source == "col":
        return re.compile(r"col:[A-Za-z0-9]+")
    if source == "gtdb":
        return re.compile(r"gtdb:[dpcofgs]__.+", re.DOTALL)
    if source == "wikidata":
        return re.compile(r"wikidata:Q[0-9]+")
    return re.compile(rf"({source}:)?[0-9]+")


_REST_CANDIDATES = {
    "gbif": _gbif_candidates, "col": _col_candidates, "worms": _worms_candidates,
    "itis": _itis_candidates, "inat": _inat_candidates, "pbdb": _pbdb_candidates,
    "gtdb": _gtdb_candidates, "irmng": _irmng_candidates, "bold": _bold_candidates,
    "wikidata": _wikidata_candidates,
}


def _source_candidates(source, search_names, verbose=False):
    """
    Candidates of exact names in a source: a dict with the list of candidates
    (``{"id", "name", "synonym"}``) of every name, or None when the request
    failed.
    """
    if source == "ott":
        return _ott_match_names(search_names, verbose=verbose)
    if source in _REST_CANDIDATES:
        finder = _REST_CANDIDATES[source]
        return {name: finder(name, verbose=verbose) for name in search_names}
    if _taxdump_active():
        return dict(zip(search_names, _taxdump_candidates(search_names)))
    found = [_ncbi_search(name, verbose=verbose) for name in search_names]
    ids = [identifier for entry in found if entry for identifier in entry]
    if ids:
        _ncbi_fetch(ids, verbose=verbose)
    candidates_by_name = {}
    for name, entry in zip(search_names, found):
        if entry is None:
            candidates_by_name[name] = None
            continue
        candidates = []
        for identifier in entry:
            cached = _cache().get(f"src_ncbi_lin_{re.sub(r'^ncbi:', '', identifier)}")
            candidates.append({
                "id": identifier,
                "name": None if cached is None else cached["lineage"][-1],
                "synonym": False,
            })
        candidates_by_name[name] = candidates
    return candidates_by_name


def _resolve_external(names, source, within_clade, verbose, progress, failed,
                      fuzzy=False, max_distance=2):
    """
    Resolve unique, normalized names in an external source. Returns the
    records (one per name, with the fields used by taxo_resolve()) and the
    approximate matches, a dict from name to ``(matched name, distance)``
    (empty unless ``fuzzy``).
    """
    pattern = _source_id_pattern(source)
    is_id = [pattern.fullmatch(name) is not None for name in names]
    search_names = [name for name, flag in zip(names, is_id) if not flag]

    candidates_by_name = _source_candidates(source, search_names, verbose)

    records = []
    for k, (name, flag) in enumerate(zip(names, is_id), start=1):
        if flag:
            record = _resolve_external_id(name, source, verbose, failed)
        else:
            record = _resolve_external_name(
                name, candidates_by_name.get(name), source, within_clade,
                verbose, failed,
            )
        records.append(record)
        if progress:
            _fetch._message(f"Resolving taxa [{k}/{len(names)}]: {name}")

    # Names the source does not know are matched approximately, and the
    # matches recorded.
    matches = {}
    if fuzzy:
        # Only names the source does not know at all: a name that was found
        # but lies outside `within` is not a misspelling.
        pending = [
            k for k, flag in enumerate(is_id)
            if not flag and not candidates_by_name.get(names[k])
            and records[k]["status"] == "unresolved"
        ]
        found = _fuzzy_candidates(
            source, [names[k] for k in pending], max_distance, verbose=verbose
        ) if pending else {}
        for k in pending:
            candidates = found[names[k]]
            if not candidates:
                continue
            # The closest names only; ties stay ambiguous.
            closest = min(c["distance"] for c in candidates)
            candidates = [c for c in candidates if c["distance"] == closest]
            record = _resolve_external_name(
                names[k], candidates, source, within_clade, verbose, failed
            )
            if record["status"] not in ("resolved", "ambiguous"):
                continue
            records[k] = record
            matched = next(c for c in candidates if c["id"] == record["id"])
            matches[names[k]] = (matched["name"], matched["distance"])
            if verbose:
                _fetch._message(
                    f"Matched {names[k]!r} approximately to {matched['name']!r}."
                )
    return records, matches


def _candidate_frame(candidates):
    return pd.DataFrame(
        {
            "id": pd.Series([c["id"] for c in candidates], dtype="object"),
            "name": pd.Series([c["name"] for c in candidates], dtype="object"),
        }
    )


def _resolve_external_id(value, source, verbose, failed):
    identifier = value if value.startswith(f"{source}:") else f"{source}:{value}"
    record = _source_lineage(source, identifier, verbose=verbose)
    if record is None:
        return failed(value, "retrieval_error")
    lineage = record["lineage"]
    name = lineage[-1]
    return {
        "input": value,
        "resolved_name": name,
        "id": identifier,
        "status": "resolved",
        "n_candidates": 1,
        "lineage_depth": len(lineage),
        "lineage": list(lineage),
        "candidates": _candidate_frame([{"id": identifier, "name": name}]),
        "ranks": list(record["ranks"]),
    }


def _resolve_external_name(value, candidates, source, within_clade, verbose, failed):
    if candidates is None:
        return failed(value, "retrieval_error")
    # NCBI candidates have no name when their lineage could not be retrieved.
    named = [c for c in candidates if c["name"] is not None]
    if candidates and not named:
        return failed(value, "retrieval_error")
    candidates = named
    if not candidates:
        return failed(value, "unresolved")

    # Exact matches of the queried name take precedence over matches through
    # synonyms or other names, as the lineage match does for The Taxonomicon.
    exact = [c for c in candidates if c["name"].lower() == value.lower()]
    if exact:
        candidates = exact
    # NCBI returns identifiers in no particular order; lower (older)
    # identifiers come first, which is deterministic and usually puts the
    # best-known taxon first.
    if source == "ncbi":
        candidates = sorted(candidates, key=lambda c: float(re.sub(r"^ncbi:", "", c["id"])))
    candidates = sorted(candidates, key=lambda c: c["synonym"])

    needs_all = within_clade is not None or len(candidates) > 1
    records = [
        _source_lineage(source, c["id"], verbose=verbose) if needs_all or i == 0 else None
        for i, c in enumerate(candidates)
    ]
    if len(candidates) > 1:
        keep = _fetch._outermost_candidates(
            [None if r is None else r["lineage"] for r in records]
        )
        candidates = [c for c, flag in zip(candidates, keep) if flag]
        records = [r for r, flag in zip(records, keep) if flag]
    if within_clade is not None:
        if all(r is None for r in records):
            return failed(value, "retrieval_error", _candidate_frame(candidates))
        inside = [
            r is not None and within_clade in {node.casefold() for node in r["lineage"]}
            for r in records
        ]
        if not any(inside):
            return failed(value, "unresolved")
        candidates = [c for c, flag in zip(candidates, inside) if flag]
        records = [r for r, flag in zip(records, inside) if flag]
    record = records[0]
    if record is None:
        return failed(value, "retrieval_error", _candidate_frame(candidates))
    lineage = record["lineage"]
    n = len(candidates)
    return {
        "input": value,
        "resolved_name": lineage[-1],
        "id": candidates[0]["id"],
        "status": "ambiguous" if n > 1 else "resolved",
        "n_candidates": n,
        "lineage_depth": len(lineage),
        "lineage": list(lineage),
        "candidates": _candidate_frame(candidates),
        "ranks": list(record["ranks"]),
    }


def _source_metadata(source):
    if source == "taxonomicon":
        return {"name": "The Taxonomicon", "url": "http://taxonomicon.taxonomy.nl"}
    if source == "ott":
        return _ott_about()
    if source == "gbif":
        return _gbif_about()
    if source == "col":
        return _col_about()
    if source == "worms":
        return {
            "name": "World Register of Marine Species (WoRMS)",
            "url": "https://www.marinespecies.org",
        }
    if source == "itis":
        return {
            "name": "Integrated Taxonomic Information System (ITIS)",
            "url": "https://www.itis.gov",
        }
    if source == "inat":
        return {"name": "iNaturalist Taxonomy", "url": "https://www.inaturalist.org/taxa"}
    if source == "pbdb":
        return {"name": "The Paleobiology Database", "url": "https://paleobiodb.org"}
    if source == "gtdb":
        return {"name": "Genome Taxonomy Database (GTDB)", "url": "https://gtdb.ecogenomic.org"}
    if source == "irmng":
        return {
            "name": "Interim Register of Marine and Nonmarine Genera (IRMNG)",
            "url": "https://www.irmng.org",
        }
    if source == "bold":
        return {"name": "Barcode of Life Data System (BOLD)", "url": "https://boldsystems.org"}
    if source == "wikidata":
        return {"name": "Wikidata", "url": "https://www.wikidata.org"}
    if _taxdump_active():
        return _taxdump_about()
    return {"name": "NCBI Taxonomy", "url": "https://www.ncbi.nlm.nih.gov/taxonomy"}


# -- Comparison of sources -----------------------------------------------------

class TaxodistSourceComparison(dict):
    """Result of compare_sources(); ``print()`` shows a summary."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __str__(self):
        sources = list(self["resolutions"])
        medians = []
        for source in sources:
            depths = pd.to_numeric(self["taxa"][f"depth_{source}"], errors="coerce")
            depths = depths.dropna()
            value = float(np.median(depths)) if len(depths) else float("nan")
            medians.append(f"{source} {'NA' if math.isnan(value) else f'{value:g}'}")
        agreement = self["agreement"].copy()
        agreement["spearman"] = agreement["spearman"].round(3)
        return "\n".join([
            "Comparison of taxonomic sources",
            f"* Sources: {', '.join(sources)}",
            f"* Metric: {self['metric']}",
            f"* Taxa resolved in every source: {len(self['shared'])} of {len(self['taxa'])}",
            f"Median lineage depth: {', '.join(medians)}",
            "",
            agreement.to_string(index=False, na_rep="NA"),
        ])

    __repr__ = __str__


def compare_sources(taxa, sources=("taxonomicon", "ott", "ncbi"), metric="reciprocal",
                    ambiguity="first", within=None, permutations=999,
                    verbose=False, progress=True, seed=None):
    """
    Compare taxonomic distances across sources

    Resolves the same taxa in several taxonomic sources and compares the
    resulting classifications: the depth of every lineage in each source and
    the agreement between the distance matrices, measured by rank correlation
    and a Mantel permutation test. This shows how much an analysis depends
    on the classification it is based on.

    Parameters
    ----------
    taxa : sequence of str
        Taxon names (identifiers are specific to one source and are not
        accepted). At least three.
    sources : sequence of str
        At least two different source identifiers; see taxo_sources().
    metric : str
        Distance metric; see taxo_distance().
    ambiguity : {"first", "warn", "error"}
        How ambiguous names are handled in each source; see taxo_resolve().
        Defaults to ``"first"``, so ambiguity is reported in the result
        rather than as warnings.
    within : str, dict, or None
        Optional clade restricting the candidates: one name used for every
        source, or a dict with one name per source (clade names differ
        between sources, e.g. ``"Animalia"`` and ``"Metazoa"``).
    permutations : int
        Number of permutations of the Mantel test; 0 skips the test.
    verbose, progress : bool
        Passed to taxo_resolve().
    seed : None, int, or numpy.random.Generator
        Source of randomness for the permutations, passed to
        ``numpy.random.default_rng()`` (replaces ``set.seed()`` in R; the
        permutations are not identical to R's).

    Returns
    -------
    TaxodistSourceComparison
        A dictionary (with attribute access) containing ``resolutions`` (a
        dict of TaxodistResolution by source), ``matrices`` (distance
        matrices restricted to the taxa resolved in every source), ``shared``
        (those taxa), ``taxa`` (one row per input with, for every source, its
        ``status_<source>``, ``id_<source>``, and ``depth_<source>``),
        ``agreement`` (one row per pair of sources with ``source_a``,
        ``source_b``, ``n_taxa``, ``spearman``, and ``p_value``, NaN when not
        computed), ``metric``, and ``permutations``.

    Notes
    -----
    The Mantel test permutes the taxa of one matrix and reports the
    proportion of permutations whose correlation is at least the observed
    one, counting the observed arrangement, i.e. ``(1 + count) / (1 +
    permutations)``. Lineage depths are not comparable across sources in
    absolute terms; correlations of distances are.
    """
    from .distance import _match_metric, distance_matrix
    from .fetch import taxo_resolve

    metric = _match_metric(metric)
    if isinstance(sources, (str, bytes, Mapping)) or not isinstance(sources, Iterable):
        raise ValueError("sources must name at least two different sources.")
    sources = list(sources)
    if (
        len(sources) < 2
        or any(not isinstance(source, str) for source in sources)
        or len(set(sources)) != len(sources)
    ):
        raise ValueError("sources must name at least two different sources.")
    for source in sources:
        _match_source(source)
    if isinstance(taxa, (str, bytes, Mapping)) or not isinstance(taxa, Iterable):
        raise ValueError("taxa must be a sequence of at least three names.")
    taxa = list(taxa)
    if len(taxa) < 3 or any(not isinstance(taxon, str) for taxon in taxa):
        raise ValueError("taxa must be a sequence of at least three names.")
    if (
        isinstance(permutations, (bool, np.bool_))
        or not isinstance(permutations, numbers.Real)
        or math.isnan(permutations)
        or permutations < 0
    ):
        raise ValueError("permutations must be a single non-negative number.")
    permutations = int(permutations)

    if within is None or isinstance(within, Mapping):
        within_by_source = {
            source: (None if within is None else within.get(source)) for source in sources
        }
    else:
        if isinstance(within, (list, tuple)) and len(within) == 1:
            within = within[0]
        if not isinstance(within, str):
            raise ValueError("within must be one clade name or a dict keyed by source.")
        within_by_source = {source: within for source in sources}

    resolutions = {
        source: taxo_resolve(
            taxa, ambiguity=ambiguity, verbose=verbose, progress=progress,
            within=within_by_source[source], source=source,
        )
        for source in sources
    }

    usable = [
        resolution["status"].isin(["resolved", "ambiguous"]).to_numpy()
        for resolution in resolutions.values()
    ]
    shared_rows = np.logical_and.reduce(usable)
    # Identical inputs are compared once.
    keep = shared_rows & ~pd.Series(taxa).duplicated().to_numpy()
    shared = [taxon for taxon, flag in zip(taxa, keep) if flag]

    matrices = {
        source: distance_matrix(
            resolution.loc[keep].reset_index(drop=True), progress=False, metric=metric,
        )
        for source, resolution in resolutions.items()
    }

    table = pd.DataFrame({"input": pd.Series(taxa, dtype="object")})
    for source, resolution in resolutions.items():
        table[f"status_{source}"] = pd.Series(list(resolution["status"]), dtype="object")
        ids = pd.Series(list(resolution["id"]), dtype="object")
        table[f"id_{source}"] = ids.where(ids.notna(), None)
        table[f"depth_{source}"] = pd.array(resolution["lineage_depth"], dtype="Int64")

    rng = np.random.default_rng(seed)
    rows = []
    for a, b in itertools.combinations(sources, 2):
        r, p = _mantel(matrices[a], matrices[b], permutations, rng)
        rows.append({
            "source_a": a, "source_b": b, "n_taxa": len(shared),
            "spearman": r, "p_value": p,
        })
    agreement = pd.DataFrame(
        rows, columns=["source_a", "source_b", "n_taxa", "spearman", "p_value"]
    )
    agreement["n_taxa"] = agreement["n_taxa"].astype("int64")
    agreement["spearman"] = agreement["spearman"].astype("float64")
    agreement["p_value"] = agreement["p_value"].astype("float64")

    return TaxodistSourceComparison(
        resolutions=resolutions,
        matrices=matrices,
        shared=shared,
        taxa=table,
        agreement=agreement,
        metric=metric,
        permutations=permutations,
    )


def _lower_triangle(matrix):
    """Lower-triangle values in the column-major order of R's ``dist``."""
    values = np.asarray(matrix, dtype=float)
    cols, rows = np.triu_indices(values.shape[0], 1)
    return values[rows, cols]


def _average_ranks(values):
    """Ranks with ties given their average rank, as R's ``rank()``."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    # Runs of equal values share the mean of their positions.
    first = np.concatenate(([True], ordered[1:] != ordered[:-1]))
    starts = np.flatnonzero(first)
    ends = np.append(starts[1:], len(values))
    ranks = np.empty(len(values))
    ranks[order] = ((starts + ends + 1) / 2)[np.cumsum(first) - 1]
    return ranks


def _spearman(x, y):
    """Spearman correlation as R's ``cor(method = "spearman")``; NaN when
    either variable is constant."""
    if len(x) < 2:
        return float("nan")
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    if np.all(rx == rx[0]) or np.all(ry == ry[0]):
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _mantel(a, b, permutations, rng):
    """
    Spearman Mantel statistic between two square distance matrices over the
    same taxa, with a one-sided permutation p-value. Pairs with a non-finite
    distance in either matrix are excluded. Returns ``(r, p)``.
    """
    x = _lower_triangle(a)
    y = _lower_triangle(b)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan"), float("nan")
    r = _spearman(x[ok], y[ok])
    if math.isnan(r) or permutations == 0:
        return r, float("nan")
    mb = np.asarray(b, dtype=float)
    n = mb.shape[0]
    count = 0
    for _ in range(permutations):
        perm = rng.permutation(n)
        yp = _lower_triangle(mb[np.ix_(perm, perm)])
        okp = np.isfinite(x) & np.isfinite(yp)
        rp = _spearman(x[okp], yp[okp])
        if not math.isnan(rp) and rp >= r:
            count += 1
    return r, (1 + count) / (1 + permutations)
