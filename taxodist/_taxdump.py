"""
Offline NCBI Taxonomy from a taxdump (nodes.dmp, names.dmp, merged.dmp).

When ``taxodist.sources.NCBI_TAXDUMP`` (or the environment variable
``TAXODIST_NCBI_TAXDUMP``) names a taxdump, ``source="ncbi"`` is answered
from it instead of the NCBI E-utilities: no network, no rate limit, and
lineages identical to the online ones (they start at "cellular organisms").
This module mirrors R/taxdump.R; the configuration lives in sources.py.
"""

import io
import os
import re
import shutil
import tarfile
import tempfile
import time
import zipfile
import zlib
from datetime import datetime

import numpy as np
import pandas as pd

# Name classes that cannot be matched; the authorities and the type material
# are not names of taxa.
_IGNORED_CLASSES = ("authority", "type material")
_ARCHIVE = re.compile(r"\.(tar\.gz|tgz|zip)$", re.IGNORECASE)
_NEEDED = ("nodes.dmp", "names.dmp")
_WANTED = _NEEDED + ("merged.dmp",)
_BLOCK = 1 << 27  # bytes parsed at a time
_MAX_STEPS = 256

# The index of the taxdump in use: {"key": ..., "index": ...}.
_cache = {}


def _not_a_dump(path):
    return ValueError(f"The NCBI taxdump '{path}' is not a directory or an archive.")


def _extract(path, directory):
    """Extract the .dmp files of an archive, keeping their modification times."""
    try:
        if path.lower().endswith(".zip"):
            with zipfile.ZipFile(path) as archive:
                for info in archive.infolist():
                    name = os.path.basename(info.filename)
                    if name in _WANTED and not info.is_dir():
                        target = os.path.join(directory, name)
                        with archive.open(info) as source, open(target, "wb") as out:
                            shutil.copyfileobj(source, out)
                        stamp = time.mktime(info.date_time + (0, 0, -1))
                        os.utime(target, (stamp, stamp))
        else:
            with tarfile.open(path, "r:*") as archive:
                for member in archive:
                    name = os.path.basename(member.name)
                    if member.isfile() and name in _WANTED:
                        target = os.path.join(directory, name)
                        with archive.extractfile(member) as source, open(target, "wb") as out:
                            shutil.copyfileobj(source, out)
                        os.utime(target, (member.mtime, member.mtime))
    except (tarfile.TarError, zipfile.BadZipFile, EOFError, zlib.error):
        raise _not_a_dump(path) from None


def _files(path):
    """
    Directory with the .dmp files, and whether it is temporary: the given
    directory, or the one where an archive (taxdump.tar.gz or taxdump.zip)
    was extracted.
    """
    if os.path.isdir(path):
        directory, temporary = path, False
    elif os.path.isfile(path) and _ARCHIVE.search(path):
        directory, temporary = tempfile.mkdtemp(prefix="taxdump"), True
        try:
            _extract(path, directory)
        except ValueError:
            shutil.rmtree(directory, ignore_errors=True)
            raise
    else:
        raise _not_a_dump(path)
    if not all(os.path.isfile(os.path.join(directory, name)) for name in _NEEDED):
        if temporary:
            shutil.rmtree(directory, ignore_errors=True)
        raise ValueError(
            f"The NCBI taxdump '{path}' has no nodes.dmp and names.dmp."
        )
    return directory, temporary


def _read_dmp(file, usecols, dtypes):
    """
    The fields ``usecols`` of a .dmp file as a data frame. Fields are
    separated by "\\t|\\t" and every line ends with "\\t|"; both are turned
    into "|" in blocks, so that the C parser of pandas reads the file.
    """
    frames = []
    with open(file, "rb") as handle:
        while True:
            block = handle.read(_BLOCK)
            if not block:
                break
            block += handle.readline()
            block = block.replace(b"\r\n", b"\n")
            if block.endswith(b"\t|"):
                block = block[:-2] + b"\n"
            block = block.replace(b"\t|\n", b"\n").replace(b"\t|\t", b"|")
            frames.append(pd.read_csv(
                io.BytesIO(block), sep="|", header=None, usecols=usecols,
                dtype=dtypes, quoting=3, na_filter=False, engine="c",
                encoding_errors="replace",
            ))
    if not frames:
        return pd.DataFrame({column: [] for column in usecols})
    return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)


def _read(directory, path):
    """The tables of a taxdump; a malformed file is not in the dump format."""
    empty = ValueError(f"The NCBI taxdump '{path}' is empty or not in the dump format.")
    try:
        nodes = _read_dmp(
            os.path.join(directory, "nodes.dmp"), [0, 1, 2],
            {0: np.int64, 1: np.int64, 2: object},
        )
        names = _read_dmp(
            os.path.join(directory, "names.dmp"), [0, 1, 3],
            {0: np.int64, 1: object, 3: object},
        )
        merged_file = os.path.join(directory, "merged.dmp")
        merged = (
            _read_dmp(merged_file, [0, 1], {0: np.int64, 1: np.int64})
            if os.path.isfile(merged_file) else None
        )
    except (ValueError, pd.errors.ParserError):
        raise empty from None
    if len(nodes) == 0 or len(names) == 0:
        raise empty
    return nodes, names, merged


def load(path):
    """Read the taxdump into the index used to resolve names and lineages."""
    directory, temporary = _files(path)
    try:
        nodes, names, merged = _read(directory, path)
        dumped = os.path.getmtime(os.path.join(directory, "nodes.dmp"))
    finally:
        if temporary:
            shutil.rmtree(directory, ignore_errors=True)

    node_ids = nodes[0].to_numpy()
    # Row of every taxon, by identifier (the largest is a few million); -1
    # for identifiers that are not in the dump.
    position = np.full(int(node_ids.max()) + 1, -1, dtype=np.int64)
    position[node_ids] = np.arange(len(node_ids))

    name_ids = names[0].to_numpy()
    name_text = names[1].to_numpy()
    name_class = names[3].to_numpy()
    scientific_flag = name_class == "scientific name"
    # The first scientific name of every taxon (later ones are assigned first).
    scientific = np.full(len(node_ids), None, dtype=object)
    sci_ids = name_ids[scientific_flag][::-1]
    inside = sci_ids < len(position)
    rows = position[sci_ids[inside]]
    known = rows >= 0
    scientific[rows[known]] = name_text[scientific_flag][::-1][inside][known]

    # Names, grouped by lower-case key: a run of equal keys per name, sorted
    # by identifier within a run.
    keep = ~np.isin(name_class, _IGNORED_CLASSES)
    keys = pd.Series(name_text[keep]).str.lower()
    codes, uniques = pd.factorize(keys)
    uniques = np.asarray(uniques, dtype=object)
    order = np.argsort(uniques)
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    sorted_codes = rank[codes]
    kept_ids = name_ids[keep]
    combined = (sorted_codes << 32) | kept_ids
    arrange = np.argsort(combined, kind="stable")
    run_start = np.searchsorted(sorted_codes[arrange], np.arange(len(uniques)))
    return {
        "id": node_ids,
        "parent": nodes[1].to_numpy(),
        "rank": nodes[2].to_numpy(),
        "sci": scientific,
        "position": position,
        "unique_key": uniques[order],
        "run_start": run_start,
        "run_end": np.append(run_start[1:], len(arrange)),
        "name_id": kept_ids[arrange],
        "name_scientific": scientific_flag[keep][arrange],
        "merged": {} if merged is None else dict(zip(merged[0], merged[1])),
        "date": datetime.fromtimestamp(dumped).strftime("%Y-%m-%d"),
    }


def _stamp(path):
    """
    (path, modification time, size) of the taxdump, for the cache key. For a
    directory these are the ones of its .dmp files, so that changing a file in
    place is noticed.
    """
    parts = [os.path.abspath(path)]
    names = _WANTED if os.path.isdir(path) else (None,)
    for name in names:
        try:
            info = os.stat(path if name is None else os.path.join(path, name))
        except OSError:
            parts.append((None, None))
        else:
            parts.append((info.st_mtime_ns, info.st_size))
    return tuple(parts)


def index(path, message):
    """The index of the taxdump ``path``, loaded once per file version."""
    key = _stamp(path)
    if _cache.get("key") != key:
        message(f"Reading the NCBI taxdump {path}...")
        _cache["index"] = load(path)
        _cache["key"] = key
    return _cache["index"]


def clear():
    _cache.clear()


def _row(idx, identifier):
    """
    Row of an identifier; merged identifiers answer with the taxon they were
    merged into. None when unknown.
    """
    if re.fullmatch(r"\s*[+-]?[0-9]+\s*", identifier) is None:
        return None
    number = int(identifier)
    number = idx["merged"].get(number, number)
    if number < 1 or number >= len(idx["position"]):
        return None
    row = int(idx["position"][number])
    return None if row < 0 else row


def candidates(idx, names):
    """
    Candidates of every name: the identifiers whose scientific name is the
    name (all of them case-insensitively), or, when there are none, those
    with any other name (synonyms, common names...), as the E-utilities do.
    A list of ``{"id", "name", "synonym"}`` per name; at most fifty, the
    lowest identifiers.
    """
    queries = np.array([name.lower() for name in names], dtype=object)
    keys = idx["unique_key"]
    at = np.searchsorted(keys, queries)
    out = []
    for position, query in zip(at, queries):
        if position >= len(keys) or keys[position] != query:
            ids = np.empty(0, dtype=np.int64)
        else:
            run = slice(idx["run_start"][position], idx["run_end"][position])
            ids = idx["name_id"][run]
            scientific = idx["name_scientific"][run]
            if scientific.any():
                ids = ids[scientific]
            ids = np.unique(ids)[:50]
        out.append([
            {
                "id": f"ncbi:{identifier}",
                "name": None if row < 0 else idx["sci"][row],
                "synonym": False,
            }
            for identifier in ids.tolist()
            for row in [
                int(idx["position"][identifier])
                if identifier < len(idx["position"]) else -1
            ]
        ])
    return out


def name_distance(a, b):
    """Edit distance (insertions, deletions, substitutions) ignoring case."""
    a, b = a.lower(), b.lower()
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        current = [i]
        for j, y in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def fuzzy(idx, names, max_distance):
    """
    Misspelled names, offline: the taxa whose scientific name is within
    ``max_distance`` edits of the name (ignoring case), among those that
    start with the same letter and whose length is close. The lower-case names
    of all taxa are kept in the index after the first use. A list of
    ``{"id", "name", "synonym"}`` per name.
    """
    if "lower" not in idx:
        named = np.array([name is not None for name in idx["sci"]], dtype=bool)
        lower = [name.lower() if name is not None else "" for name in idx["sci"]]
        idx["named"] = named
        idx["lower"] = np.array(lower, dtype=object)
        idx["lower_size"] = np.array([len(name) for name in lower], dtype=np.int64)
        idx["lower_first"] = np.array([name[:1] for name in lower], dtype=object)
    out = []
    for name in names:
        query = name.lower()
        pool = np.flatnonzero(
            idx["named"]
            & (idx["lower_first"] == query[:1])
            & (np.abs(idx["lower_size"] - len(query)) <= max_distance)
        )
        rows = [
            int(row) for row in pool
            if name_distance(query, idx["lower"][row]) <= max_distance
        ]
        out.append([
            {"id": "ncbi:" + str(int(idx["id"][row])), "name": idx["sci"][row],
             "synonym": False}
            for row in rows
        ])
    return out


def lineage_rows(idx, identifier):
    """
    Rows of the lineage of an identifier, from "cellular organisms" (the
    root is not part of the lineages of the E-utilities either) to the taxon;
    None when the identifier is unknown or its parents do not reach the root.
    """
    row = _row(idx, identifier)
    if row is None:
        return None
    rows = [row]
    # The walk ends at the root (its own parent). A chain that does not reach
    # it (a cycle, or a parent that is not in the dump) is not a lineage.
    while idx["id"][row] != 1:
        parent = int(idx["parent"][row])
        if len(rows) >= _MAX_STEPS or parent < 1 or parent >= len(idx["position"]):
            return None
        row = int(idx["position"][parent])
        if row < 0:
            return None
        rows.append(row)
    rows.reverse()
    return rows[1:] if len(rows) > 1 else rows
