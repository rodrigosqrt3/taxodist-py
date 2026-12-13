"""Cleaning of scientific names before they are resolved."""

import re

import pandas as pd

_LEVELS = ("species", "genus", "infraspecific")

# Words that are not epithets: rank markers, and the connectors and particles
# of authorship ("ex", "in", "de", "van"...).
_RANK_MARKERS = frozenset(
    ["subsp", "ssp", "var", "subvar", "f", "fo", "forma", "nothosubsp", "morph"]
)
_AUTHOR_WORDS = frozenset(
    ["et", "ex", "in", "and", "de", "der", "den", "van", "von", "du", "le",
     "la", "del", "di", "da", "dos", "d'"]
)
_QUALIFIERS = frozenset(["cf", "cf.", "aff", "aff.", "nr", "nr.", "×"])

_BRACKETED = re.compile(r"[(\[][^)\]]*[)\]]")
# White space: the ASCII set, the no-break space, and the typographic spaces.
_SPACE = "[\\s  - \u0085]"
_SPACES = re.compile(_SPACE + "+")
_LEADING_BRACKET = re.compile("^" + _SPACE + r"*[(\[]")
_OPEN = re.compile(r"(sp|spp|indet|gen)(\.|[0-9]|\Z)")
# One letter (Unicode), with an optional full stop.
_ABBREVIATED = re.compile(r"[^\W\d_]\.?\Z")
_EPITHET = re.compile(r"[a-z][a-z-]*\Z")


def _is_epithet(token):
    return _EPITHET.match(token) is not None and token not in _AUTHOR_WORDS


def _is_marker(token):
    return (token[:-1] if token.endswith(".") else token) in _RANK_MARKERS


def _is_na(value):
    return value is None or value is pd.NA or (
        isinstance(value, float) and value != value
    )


def _unique(items):
    return list(dict.fromkeys(items))


def _clean_one(x, level):
    """Clean one name: returns ``(name, rank, notes)``."""
    empty = (None, None, ["empty"])
    if _is_na(x) or not _SPACES.sub("", x):
        return empty
    notes = []
    s = x
    if "_" in s:
        s = s.replace("_", " ")
        notes.append("underscores replaced")
    if "*" in s:
        s = s.replace("*", " ")
        notes.append("markup removed")
    if re.search(r"[A-Z]{2}", s) and s == s.upper():
        s = s.lower()
        notes.append("case fixed")
    # A name that starts with a bracket has no genus to keep.
    if _LEADING_BRACKET.match(s):
        return (None, None, notes + ["no genus"])
    if _BRACKETED.search(s):
        s = _BRACKETED.sub(" ", s)
        notes.append("parenthesised text removed")
    if "?" in s:
        s = s.replace("?", " ")
        notes.append("qualifier removed")
    tokens = [t for t in _SPACES.split(s) if t]
    # Commas and semicolons that separate the name from its authorship.
    tokens = [t for t in (re.sub(r"[,;]+\Z", "", t) for t in tokens) if t]
    if not tokens:
        return empty

    if tokens[0].startswith("×"):
        tokens[0] = tokens[0][1:]
        tokens = [t for t in tokens if t]
        notes.append("hybrid sign removed")
    elif len(tokens) > 1 and tokens[0] in ("x", "X"):
        tokens = tokens[1:]
        notes.append("hybrid sign removed")
    qualifier = [
        t.lower() in _QUALIFIERS or (i > 0 and t in ("x", "X"))
        for i, t in enumerate(tokens)
    ]
    if any(qualifier):
        hybrid = [t in ("x", "X", "×") for t, q in zip(tokens, qualifier) if q]
        if not all(hybrid):
            notes.append("qualifier removed")
        if any(hybrid):
            notes.append("hybrid sign removed")
        tokens = [t for t, q in zip(tokens, qualifier) if not q]
    # An abbreviated genus ("H. sapiens") cannot be expanded.
    if len(tokens) > 1 and _ABBREVIATED.match(tokens[0]):
        return (None, None, notes + ["abbreviated genus"])
    genus = ""
    if tokens:
        genus = "".join(c for c in tokens[0] if c.isalpha() or c == "-")
    if not genus or genus.lower() in ("x", "sp", "spp", "indet"):
        return (None, None, notes + ["no genus"])
    first = genus[:1].upper()
    clean_genus = (first if len(first) == 1 else genus[:1]) + genus[1:].lower()
    if clean_genus != tokens[0]:
        notes.append("case fixed")

    rest = tokens[1:]
    is_open = len(rest) > 0 and _OPEN.match(rest[0]) is not None
    epithet = None
    infra = []
    if is_open:
        notes.append("open nomenclature: genus only")
        rest = []
    elif rest and _is_epithet(rest[0]):
        epithet = rest[0]
        rest = rest[1:]
        # Infraspecific part: "var. x", "subsp. x", or a trinomial.
        while rest:
            candidate = rest[1:] if _is_marker(rest[0]) else rest
            if (not candidate or not _is_epithet(candidate[0])
                    or _is_marker(candidate[0])):
                break
            infra.append(candidate[0])
            rest = candidate[1:]
        if infra and level != "infraspecific":
            notes.append("infraspecific part dropped")
        if rest:
            notes.append("authorship removed")
    elif rest:
        notes.append("authorship removed")

    if level == "genus" or epithet is None:
        if level != "genus" and not is_open and epithet is None:
            notes.append("genus only")
        if level == "genus" and epithet is not None:
            notes.append("reduced to the genus")
        return (clean_genus, "genus", _unique(notes))
    parts = [clean_genus, epithet]
    rank = "species"
    if level == "infraspecific" and infra:
        parts += infra
        rank = "infraspecific"
    return (" ".join(parts), rank, _unique(notes))


def taxo_clean_names(x, level="species"):
    """
    Clean scientific names before resolving them

    Field data, spreadsheets and old checklists write names with more than
    the name: authorship (``Quercus robur L.``), years (``Panthera leo
    (Linnaeus, 1758)``), open nomenclature (``Carex sp.``, ``Rana cf.
    temporaria``), rank markers (``Salix alba var. vitellina``), hybrid
    signs, underscores (``Homo_sapiens``) and wrong capitalisation. The
    taxonomic sources match a clean name, so ``taxo_clean_names()`` reduces
    each name to the part they can resolve, and says what it changed. It
    works offline, in plain text, and does not check that the name exists.

    Names in open nomenclature (``sp.``, ``spp.``, ``indet.``), and names
    that have only a genus, are reduced to the genus. Qualifiers (``cf.``,
    ``aff.``, ``nr.``, ``?``) are dropped and the name is kept. A hybrid sign
    before the genus or between the epithets is dropped. Anything after the
    epithets that is not an epithet, such as an author, a year, or a
    parenthesised subgenus or author, is dropped. Markdown emphasis (``*``)
    is removed. A name with an abbreviated genus (``H. sapiens``) cannot be
    expanded and gives ``None``. A second word with a capital letter is read
    as authorship (``Carex Linnaeus`` gives ``Carex``, and so does ``Homo
    Sapiens``; the ``note`` says "authorship removed").

    Parameters
    ----------
    x : str or sequence of str
        The names. ``None`` and NaN values, and blank strings, give ``None``.
    level : {"species", "genus", "infraspecific"}
        What to keep: ``"species"`` (default) is the genus and the specific
        epithet (``Panthera leo``); ``"genus"`` only the genus;
        ``"infraspecific"`` also keeps a subspecies, variety or form
        (``Salix alba vitellina``, without the rank marker).

    Returns
    -------
    pandas.DataFrame
        One row per name, with columns ``input``, ``name`` (the clean name),
        ``rank`` (``"genus"``, ``"species"``, ``"infraspecific"`` or
        ``None``), ``changed`` (whether ``name`` differs from ``input``) and
        ``note`` (what was done, separated by ``"; "``; empty when nothing
        was).

    Examples
    --------
    >>> taxo_clean_names(["Panthera leo (Linnaeus, 1758)", "Carex sp."])
    >>> taxo_clean_names("Salix alba var. vitellina", level="infraspecific")
    """
    if level not in _LEVELS:
        raise ValueError(
            "'level' should be one of "
            + ", ".join(f'"{v}"' for v in _LEVELS) + "."
        )
    if isinstance(x, str):
        x = [x]
    try:
        values = list(x)
    except TypeError:
        raise TypeError("`x` must be a character vector.") from None
    if not all(_is_na(v) or isinstance(v, str) for v in values):
        raise TypeError("`x` must be a character vector.")
    cleaned = [_clean_one(v, level) for v in values]
    return pd.DataFrame({
        "input": pd.Series(values, dtype=object),
        "name": pd.Series([c[0] for c in cleaned], dtype=object),
        "rank": pd.Series([c[1] for c in cleaned], dtype=object),
        "changed": pd.Series(
            [not _is_na(v) and c[0] != v for v, c in zip(values, cleaned)],
            dtype=bool,
        ),
        "note": pd.Series(["; ".join(c[2]) for c in cleaned], dtype=object),
    })
