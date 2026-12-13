# Porting taxodist 0.9.0 (R) to Python and Julia

This document lists every change made in taxodist 0.9.0 for R and how each one
is mirrored in the Python (`taxodist-python`) and Julia (`taxodist-jl`)
implementations. The R package is the reference implementation; the JSON
bundle format (schema 1.0) is unchanged and must stay compatible across all
three languages.

## Bug fixes

| # | R 0.9.0 change | Python | Julia |
|---|----------------|--------|-------|
| 1 | `taxo_resolve()` truncates the selected lineage exactly like `get_lineage()` (shared helper `.finalize_lineage()`), so `distance_matrix(taxo_resolve(x)) == distance_matrix(x)` and `resolved_name` is the queried taxon (e.g. *Periplaneta*). | `_finalize_lineage()` used by `get_lineage()` and `taxo_resolve()` | `_finalize_lineage()` used by `get_lineage()` and `taxo_resolve()` |
| 2 | Cleaned and uncleaned lineages are cached under different keys (`lin_<id>` / `rawlin_<id>`); one request fills both. | same keys | same keys |
| 3 | Names are normalized (trim, collapse whitespace) before lookup/caching, and the queried name is located in the lineage case-insensitively (exact match first). | same | same |
| 4 | `taxo_heatmap()` no longer forwards plotting arguments to `distance_matrix()`; `verbose`/`progress` are explicit. | user `cmap`/`annot` override the defaults instead of raising "multiple values"; `verbose`/`progress` explicit | plot keyword arguments go to `Plots.heatmap`; `verbose`/`progress` explicit |
| 5 | Using a bundle (`print`, `distance_matrix(bundle)`) validates structure only; the full distance recomputation runs on write/read. | `validate_taxodist_bundle(bundle, check_distances=True)` | `validate_taxodist_bundle(bundle; check_distances=true)` |
| 6 | `cache_info()` reports taxon names (`taxa`) and IDs (`ids`). | same | same |
| 7 | `get_lineage_by_id()` rejects several IDs with a clear error and accepts numeric IDs. | `TypeError` for list/tuple/set | `ArgumentError` for vectors; accepts `Integer` |
| 8 | `check_coverage()` returns `NA` when the server cannot be reached (a new internal lookup reports `found` / `not_found` / `retrieval_error`). | nullable `boolean` Series with `pd.NA` | `covered::Union{Missing,Bool}` |
| 9 | `focal_distances()` reports the lineage node as MRCA for identical taxa. | removed the shortcut | already correct |
| 10 | Scraped text is escaped in cli warnings. | not applicable | not applicable |
| 11 | — | User-Agent and bundle `software.version` now come from `__version__` instead of a hard-coded string | already used `TAXODIST_VERSION` |

## Performance

* Distance matrices are computed from integer prefix identifiers: each node is
  mapped to an integer identifying its full path from the root, so the MRCA
  depth of two taxa is the number of depths at which the identifiers agree.
  Python uses NumPy broadcasting; Julia uses tight integer loops.
* HTTP requests are retried with exponential backoff after network errors and
  5xx responses. Number of attempts: R `options(taxodist.max_tries = 3)`,
  Python `taxodist.fetch.MAX_TRIES = 3`, Julia `Taxodist.MAX_TRIES[] = 3`.

## New features

| R | Python | Julia |
|---|--------|-------|
| `taxo_tree()` → `phylo` | `taxo_tree()` → `TaxodistTree` (same fields as an ape `phylo`, plus `to_newick()` and `cophenetic()`) | `taxo_tree()` → `TaxodistTree` (+ `newick(tree)`, `cophenetic(tree)`) |
| `cross_distances(x, y)` | `cross_distances(x, y)` → `DataFrame` | `cross_distances(x, y)` → labelled matrix |
| `compare_bundles(old, new)` | `compare_bundles(old, new)` | `compare_bundles(old, new)` |
| `taxo_resolve(..., within=)` / `taxo_bundle(..., within=)` | same | same |
| `save_cache()` / `load_cache()` default to a per-user cache file | default file under the user cache directory (`TAXODIST_CACHE_DIR` overrides) | same |

Tree branch lengths: an internal node for a clade at depth `h` sits at height
`1 / (2h)`, tips at height 0; identical lineages are joined at height 0.
Patristic distances therefore equal `distance_matrix()` exactly.

`compare_bundles()` returns, per input label, one of `unchanged`, `added`,
`removed`, `status_changed`, `id_changed`, `lineage_changed`, plus the list of
pairs (present in both bundles) whose distance changed.
