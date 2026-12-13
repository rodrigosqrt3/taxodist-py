"""
Offline NCBI Taxonomy from a taxdump (mirrors the tests of the R package).

The fixture in fixtures/taxdump is a small real extract of the taxdump, shared
with the R and Julia implementations (tools/make_taxdump_fixture.R in R).
"""
import io
import json
import os
import re
import tarfile
import time
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import taxodist
from taxodist import _taxdump, sources

HERE = os.path.dirname(__file__)
DUMP = os.path.join(HERE, "fixtures", "taxdump")

NAMES = [
    "Homo", "Pan", "Mus", "Drosophila", "Nereis", "Quercus",
    "Fakeosaurus", "human", "Homo sapiens",
]
IDS = ["ncbi:9606", "9598"]


@pytest.fixture
def dump(monkeypatch):
    """Configure a taxdump with ``use(path)``; restored (and unloaded) after."""
    monkeypatch.delenv("TAXODIST_NCBI_TAXDUMP", raising=False)
    _taxdump.clear()

    def use(path):
        monkeypatch.setattr(sources, "NCBI_TAXDUMP", path)
        _taxdump.clear()
    yield use
    _taxdump.clear()


def write_taxdump(tmp_path, nodes, names, merged=None, name="dump"):
    """nodes: (id, parent, rank); names: (id, name, class); merged: (old, new)."""
    directory = tmp_path / name
    directory.mkdir()
    tail = "\t|\t".join(["0"] * 8)
    (directory / "nodes.dmp").write_text("".join(
        f"{i}\t|\t{p}\t|\t{r}\t|\t\t|\t{tail}\t|\t\t|\n" for i, p, r in nodes
    ), encoding="utf-8")
    (directory / "names.dmp").write_text("".join(
        f"{i}\t|\t{n}\t|\t\t|\t{c}\t|\n" for i, n, c in names
    ), encoding="utf-8")
    if merged is not None:
        (directory / "merged.dmp").write_text(
            "".join(f"{o}\t|\t{n}\t|\n" for o, n in merged), encoding="utf-8"
        )
    return str(directory)


def small_taxdump(tmp_path, merged=None, name="dump"):
    """root > cellular organisms > Gen > Gen alpha / Gen beta, with synonyms."""
    return write_taxdump(
        tmp_path,
        nodes=[(1, 1, "no rank"), (10, 1, "no rank"), (20, 10, "genus"),
               (30, 20, "species"), (31, 20, "species")],
        names=[(1, "root", "scientific name"), (10, "cellular organisms", "scientific name"),
               (20, "Gen", "scientific name"), (30, "Gen alpha", "scientific name"),
               (31, "Gen beta", "scientific name"), (30, "alpha", "common name"),
               (31, "alpha", "synonym"), (20, "Gen", "authority")],
        merged=merged, name=name,
    )


def test_the_offline_taxonomy_reproduces_the_recorded_online_resolutions(dump):
    with open(os.path.join(HERE, "fixtures", "sources", "expected_resolutions.json"),
              encoding="utf-8") as handle:
        expected = json.load(handle)
    for key in ("ncbi", "ncbi_within_metazoa"):
        within = "Metazoa" if "within" in key else None
        dump(DUMP)
        res = taxodist.taxo_resolve(
            NAMES + IDS, source="ncbi", progress=False, ambiguity="first", within=within,
        )
        records = expected[key]["records"]
        assert len(res) == len(records)
        for i, rec in enumerate(records):
            info = f"{key} {rec['input']}"
            row = res.iloc[i]
            assert row["status"] == rec["status"], info
            assert row["id"] == rec["id"], info
            assert row["n_candidates"] == rec["n_candidates"], info
            assert row["lineage"] == rec["lineage"], info
            assert row["ranks"] == rec["ranks"], info
            assert list(row["candidates"]["id"]) == [c["id"] for c in rec["candidates"]], info
        assert re.fullmatch(r"NCBI Taxonomy \(taxdump [0-9]{4}-[0-9]{2}-[0-9]{2}\)", res.source)
        assert res.source_url == "https://www.ncbi.nlm.nih.gov/taxonomy"


def test_the_taxdump_is_set_by_the_environment_variable_first(dump, monkeypatch):
    dump("")
    assert sources._taxdump_path() == "" and not sources._taxdump_active()
    monkeypatch.setattr(sources, "NCBI_TAXDUMP", None)
    assert sources._taxdump_path() == ""
    dump("opt")
    assert sources._taxdump_path() == "opt" and sources._taxdump_active()
    monkeypatch.setenv("TAXODIST_NCBI_TAXDUMP", "from-env")
    assert sources._taxdump_path() == "from-env"
    monkeypatch.setenv("TAXODIST_NCBI_TAXDUMP", "")
    assert sources._taxdump_path() == "opt"
    monkeypatch.delenv("TAXODIST_NCBI_TAXDUMP")
    for bad in (3, ["a", "b"], b"x"):
        dump(bad)
        with pytest.raises(ValueError, match="must be one path"):
            sources._taxdump_path()


def test_a_missing_or_incomplete_taxdump_is_an_error(dump, tmp_path):
    dump(str(tmp_path / "nowhere"))
    with pytest.raises(ValueError, match="not a directory or an archive"):
        sources._taxdump_index()
    dump(str(tmp_path / "x.tar.gz"))
    with pytest.raises(ValueError, match="not a directory or an archive"):
        sources._taxdump_index()
    empty = tmp_path / "empty"
    empty.mkdir()
    dump(str(empty))
    with pytest.raises(ValueError, match="has no nodes.dmp and names.dmp"):
        sources._taxdump_index()
    blank = tmp_path / "blank"
    blank.mkdir()
    for name in ("nodes.dmp", "names.dmp"):
        (blank / name).write_text("")
    dump(str(blank))
    with pytest.raises(ValueError, match="empty or not in the dump format"):
        sources._taxdump_index()
    garbage = tmp_path / "garbage"
    garbage.mkdir()
    for name in ("nodes.dmp", "names.dmp"):
        (garbage / name).write_text("one\n|two|\n")
    dump(str(garbage))
    with pytest.raises(ValueError, match="empty or not in the dump format"):
        sources._taxdump_index()
    # A malformed taxdump is not a lineage, and resolving reports the error.
    with pytest.raises(ValueError, match="dump format"):
        taxodist.taxo_resolve(["ncbi:1"], source="ncbi", progress=False)


def test_the_index_is_read_once_and_again_when_the_taxdump_changes(dump, tmp_path, capsys):
    first = small_taxdump(tmp_path)
    dump(first)
    sources._taxdump_index()
    assert f"Reading the NCBI taxdump {first}..." in capsys.readouterr().err
    sources._taxdump_index()
    assert capsys.readouterr() == ("", "")
    # The same path with changed files is read again.
    with open(os.path.join(first, "names.dmp"), "a", encoding="utf-8") as handle:
        handle.write("40\t|\tNew\t|\t\t|\tscientific name\t|\n")
    sources._taxdump_index()
    assert "Reading the NCBI taxdump" in capsys.readouterr().err
    sources._taxdump_index()
    assert capsys.readouterr().err == ""
    sources.NCBI_TAXDUMP = DUMP
    sources._taxdump_index()
    captured = capsys.readouterr()
    assert "Reading the NCBI taxdump" in captured.err and captured.out == ""


def make_tar(tmp_path, name="taxdump.tar.gz", prefix="", mtime=None):
    path = str(tmp_path / name)
    with tarfile.open(path, "w:gz") as archive:
        folder = tarfile.TarInfo(prefix.rstrip("/") or ".")
        folder.type = tarfile.DIRTYPE
        archive.addfile(folder)
        for file in ("nodes.dmp", "names.dmp", "merged.dmp"):
            info = archive.gettarinfo(os.path.join(DUMP, file), arcname=prefix + file)
            if mtime is not None:
                info.mtime = mtime
            with open(os.path.join(DUMP, file), "rb") as handle:
                archive.addfile(info, handle)
        other = tarfile.TarInfo("readme.txt")
        archive.addfile(other, io.BytesIO(b""))
    return path


def test_archives_of_the_taxdump_are_read(dump, tmp_path):
    dump(DUMP)
    direct = sources._taxdump_lineage("ncbi:9606")
    stamp = time.mktime((2024, 3, 5, 12, 0, 0, 0, 0, -1))
    tar = make_tar(tmp_path, mtime=stamp)
    nested = make_tar(tmp_path, "nested.tgz", prefix="taxdump/", mtime=stamp)
    archive = str(tmp_path / "taxdump.zip")
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(zipfile.ZipInfo("taxdump/"), "")
        for file in ("nodes.dmp", "names.dmp", "merged.dmp"):
            info = zipfile.ZipInfo(file, date_time=(2024, 3, 5, 12, 0, 0))
            with open(os.path.join(DUMP, file), "rb") as source:
                handle.writestr(info, source.read())
        handle.writestr("other.txt", "x")
    for path in (tar, nested, archive):
        dump(path)
        assert sources._taxdump_lineage("ncbi:9606") == direct
        assert sources._taxdump_about()["name"] == "NCBI Taxonomy (taxdump 2024-03-05)"
    # Temporary extractions are removed.
    import glob
    import tempfile
    assert glob.glob(os.path.join(tempfile.gettempdir(), "taxdump*", "nodes.dmp")) == []


def test_broken_archives_are_not_archives(dump, tmp_path):
    for name in ("bad.tar.gz", "bad.zip"):
        (tmp_path / name).write_bytes(b"not an archive")
        dump(str(tmp_path / name))
        with pytest.raises(ValueError, match="not a directory or an archive"):
            sources._taxdump_index()
    # An archive without the needed files.
    path = str(tmp_path / "empty.tar.gz")
    with tarfile.open(path, "w:gz") as archive:
        archive.addfile(tarfile.TarInfo("readme.txt"), io.BytesIO(b""))
    dump(path)
    with pytest.raises(ValueError, match="has no nodes.dmp and names.dmp"):
        sources._taxdump_index()


def test_lineages_follow_ncbi_without_the_root_with_merged_and_unknown_ids(dump):
    dump(DUMP)
    human = sources._taxdump_lineage("ncbi:9606")
    assert human["lineage"][0] == "cellular organisms"
    assert human["lineage"][-1] == "Homo sapiens"
    assert human["ranks"][-1] == "Species" and human["ranks"][0] is None
    merged = pd.read_csv(os.path.join(DUMP, "merged.dmp"), sep=r"\s*\|\s*", engine="python",
                         header=None, usecols=[0, 1])
    old, new = int(merged[0][0]), int(merged[1][0])
    assert sources._taxdump_lineage(f"ncbi:{old}") == sources._taxdump_lineage(f"ncbi:{new}")
    assert sources._taxdump_lineage("ncbi:1")["lineage"] == ["root"]
    for unknown in ("ncbi:99999999", "ncbi:2", "ncbi:abc", "ncbi:0", "ncbi:-5", "ncbi:1.5"):
        assert sources._taxdump_lineage(unknown) is None
    res = taxodist.taxo_resolve(["ncbi:99999999"], source="ncbi", progress=False)
    assert res["status"][0] == "retrieval_error"


def test_broken_parent_chains_are_not_lineages(dump, tmp_path):
    # A cycle, a parent beyond the dump, no parent, and a parent that is
    # missing although it is within range.
    path = write_taxdump(
        tmp_path,
        nodes=[(1, 1, "no rank"), (2, 3, "no rank"), (3, 2, "no rank"), (4, 99, "no rank"),
               (5, 0, "no rank"), (7, 6, "no rank"), (8, 1, "no rank")],
        names=[(i, f"n{i}", "scientific name") for i in (1, 2, 3, 4, 5, 7, 8)],
    )
    dump(path)
    for identifier in ("ncbi:2", "ncbi:4", "ncbi:5", "ncbi:7"):
        assert sources._taxdump_lineage(identifier) is None
    assert sources._taxdump_lineage("ncbi:8")["lineage"] == ["n8"]
    # A long chain that does reach the root is a lineage; a longer one is not.
    long_nodes = [(1, 1, "no rank")] + [(i, i - 1, "no rank") for i in range(2, 300)]
    path = write_taxdump(
        tmp_path, nodes=long_nodes, name="long",
        names=[(i, f"n{i}", "scientific name") for i, _, _ in long_nodes],
    )
    dump(path)
    assert len(sources._taxdump_lineage("ncbi:200")["lineage"]) == 199
    assert sources._taxdump_lineage("ncbi:290") is None


def test_a_taxon_without_a_scientific_name_has_no_lineage(dump, tmp_path):
    path = write_taxdump(
        tmp_path,
        nodes=[(1, 1, "no rank"), (2, 1, "genus"), (3, 1, "genus")],
        names=[(1, "root", "scientific name"), (2, "Anon", "synonym"),
               (3, "Dup", "scientific name"), (3, "Other", "scientific name"),
               (9, "Beyond", "scientific name")],
    )
    dump(path)
    assert sources._taxdump_lineage("ncbi:2") is None
    # The first scientific name of a taxon is its name.
    assert sources._taxdump_lineage("ncbi:3")["lineage"] == ["Dup"]
    assert _taxdump.candidates(sources._taxdump_index(), ["beyond"])[0] == [
        {"id": "ncbi:9", "name": None, "synonym": False}
    ]


def test_names_match_the_scientific_name_first_then_the_other_names(dump, tmp_path):
    dump(small_taxdump(tmp_path))
    index = sources._taxdump_index()
    # "Gen" has an authority row too; authorities are not names of taxa.
    assert _taxdump.candidates(index, ["gen"])[0] == [
        {"id": "ncbi:20", "name": "Gen", "synonym": False}
    ]
    # "alpha" is no scientific name: the common name and the synonym match.
    alpha, nothing = _taxdump.candidates(index, ["ALPHA", "nothing"])
    assert [c["id"] for c in alpha] == ["ncbi:30", "ncbi:31"]
    assert [c["name"] for c in alpha] == ["Gen alpha", "Gen beta"]
    assert nothing == []
    assert _taxdump.candidates(index, []) == []
    with pytest.warns(UserWarning, match="alpha"):
        res = taxodist.taxo_resolve(["Gen beta", "alpha", "9"], source="ncbi", progress=False)
    assert list(res["status"]) == ["resolved", "ambiguous", "retrieval_error"]
    assert res["lineage"][0] == ["cellular organisms", "Gen", "Gen beta"]
    stamp = os.path.getmtime(os.path.join(sources._taxdump_path(), "nodes.dmp"))
    assert res.source == f"NCBI Taxonomy (taxdump {datetime.fromtimestamp(stamp):%Y-%m-%d})"


def test_at_most_fifty_candidates_are_kept_the_lowest_identifiers(dump, tmp_path):
    count = 60
    path = write_taxdump(
        tmp_path,
        nodes=[(1, 1, "no rank")] + [(100 + i, 1, "genus") for i in range(1, count + 1)],
        names=[(1, "root", "scientific name")]
        + [(100 + i, "Same", "scientific name") for i in range(1, count + 1)],
    )
    dump(path)
    same = _taxdump.candidates(sources._taxdump_index(), ["same"])[0]
    assert [c["id"] for c in same] == [f"ncbi:{100 + i}" for i in range(1, 51)]


def test_the_binary_search_of_names_agrees_with_a_dictionary(dump):
    dump(DUMP)
    index = sources._taxdump_index()
    keys = index["unique_key"]
    assert list(keys) == sorted(keys) and len(set(keys)) == len(keys)
    positions = {key: i for i, key in enumerate(keys)}
    rng = np.random.default_rng(1)
    queries = [keys[i] for i in rng.integers(0, len(keys), 40)]
    queries += ["nothing", "", "homo ", "Ã¼ber", "zzzz", "cafÃ©"]
    found = np.searchsorted(keys, np.array(queries, dtype=object))
    for query, at in zip(queries, found):
        hit = at < len(keys) and keys[at] == query
        assert (query in positions) == hit
        if hit:
            assert positions[query] == at
    # Every kept name of the dump is found by its lower-case key.
    for query in ("homo sapiens", "human", "homo"):
        assert query in positions


def test_a_dump_with_many_blocks_is_read_like_one(monkeypatch):
    whole = _taxdump._read_dmp(os.path.join(DUMP, "nodes.dmp"), [0, 1, 2],
                               {0: np.int64, 1: np.int64, 2: object})
    monkeypatch.setattr(_taxdump, "_BLOCK", 200)
    blocks = _taxdump._read_dmp(os.path.join(DUMP, "nodes.dmp"), [0, 1, 2],
                                {0: np.int64, 1: np.int64, 2: object})
    pd.testing.assert_frame_equal(whole, blocks)


def test_dumps_without_a_final_newline_or_with_crlf_are_read(tmp_path):
    file = tmp_path / "nodes.dmp"
    file.write_bytes(b"1\t|\t1\t|\tno rank\t|\r\n2\t|\t1\t|\tgenus\t|")
    frame = _taxdump._read_dmp(str(file), [0, 1, 2], {0: np.int64, 1: np.int64, 2: object})
    assert frame.values.tolist() == [[1, 1, "no rank"], [2, 1, "genus"]]
    file.write_bytes(b"")
    assert len(_taxdump._read_dmp(str(file), [0, 1], {0: np.int64, 1: np.int64})) == 0


def test_without_a_taxdump_the_eutilities_are_used(dump):
    dump("")
    assert sources._source_metadata("ncbi") == {
        "name": "NCBI Taxonomy", "url": "https://www.ncbi.nlm.nih.gov/taxonomy",
    }


def test_clean_true_searches_the_cleaned_names_and_keeps_the_inputs(dump):
    dump(DUMP)
    dirty = ["Homo sapiens (Linnaeus, 1758)", "PAN sp.", "MUS L.", "9606",
             "ncbi:9598", "Fakeosaurus cf. rex"]
    res = taxodist.taxo_resolve(
        dirty, source="ncbi", progress=False, ambiguity="first", clean=True,
    )
    assert list(res["input"]) == dirty
    assert list(res["status"][:5]) == ["resolved"] * 5
    assert [res["id"][i] for i in (0, 3, 4)] == ["ncbi:9606", "ncbi:9606", "ncbi:9598"]
    assert res["resolved_name"][1] == "Pan"
    assert res["status"][5] == "unresolved"
    assert list(res.cleaning["name"][:3]) == ["Homo sapiens", "Pan", "Mus"]
    # Without clean, the dirty names are not found and nothing is recorded.
    plain = taxodist.taxo_resolve(
        dirty[:2], source="ncbi", progress=False, ambiguity="first",
    )
    assert list(plain["status"]) == ["unresolved", "unresolved"]
    assert plain.cleaning is None
    # A name that cannot be cleaned is searched as written.
    odd = taxodist.taxo_resolve(["()"], source="ncbi", progress=False, clean=True)
    assert list(odd["status"]) == ["unresolved"]
    for bad in (None, "yes", 1):
        with pytest.raises(ValueError, match="must be True or False"):
            taxodist.taxo_resolve(["Homo"], clean=bad)


def test_fuzzy_matching_works_offline_in_the_taxdump(dump, tmp_path):
    directory = write_taxdump(
        tmp_path,
        nodes=[(1, 1, "no rank"), (10, 1, "no rank"), (20, 10, "genus"),
               (30, 20, "species"), (31, 20, "species"), (40, 20, "species")],
        names=[(1, "root", "scientific name"), (10, "cellular organisms", "scientific name"),
               (20, "Gen", "scientific name"), (30, "Gen alpha", "scientific name"),
               (31, "Gen beta", "scientific name"), (40, "Gen alphe", "synonym")],
        name="fuzzy",
    )
    dump(directory)
    res = taxodist.taxo_resolve(
        ["Gen alpa", "Gen alpha", "Xen alpha", "Gen"], source="ncbi", progress=False,
        fuzzy=True,
    )
    assert list(res["status"]) == ["resolved", "resolved", "unresolved", "resolved"]
    assert res["resolved_name"][0] == "Gen alpha"
    assert list(res.fuzzy["input"]) == ["Gen alpa"]
    assert list(res.fuzzy["matched"]) == ["Gen alpha"]
    assert list(res.fuzzy["distance"]) == [1]
    # A smaller distance refuses the match; the names are indexed only once.
    strict = taxodist.taxo_resolve(
        ["Gen alpa"], source="ncbi", progress=False, fuzzy=True, max_distance=0
    )
    assert list(strict["status"]) == ["unresolved"]
    assert "lower" in sources._taxdump_index()
    # The index of another taxdump is not reused.
    dump(DUMP)
    again = sources._fuzzy_candidates("ncbi", ["Homo sapien"], 2)["Homo sapien"]
    assert "Homo sapiens" in [c["name"] for c in again]


def test_the_taxdump_is_read_again_when_its_files_are_rewritten_in_place(dump, tmp_path):
    first = small_taxdump(tmp_path)
    dump(first)
    assert sources._taxdump_candidates(["Gen alpha"])[0][0]["id"] == "ncbi:30"
    names_file = os.path.join(first, "names.dmp")
    with open(names_file, encoding="utf-8") as handle:
        lines = handle.read()
    with open(names_file, "w", encoding="utf-8") as handle:
        handle.write(lines + "31\t|\tGen gamma\t|\t\t|\tsynonym\t|\n")
    stamp = os.path.getmtime(names_file) + 5
    os.utime(names_file, (stamp, stamp))
    assert sources._taxdump_candidates(["Gen gamma"])[0][0]["id"] == "ncbi:31"
