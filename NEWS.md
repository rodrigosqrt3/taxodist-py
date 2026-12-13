# taxodist 0.1.0

* Initial release
* Compute taxonomic distances between any two taxa using The Taxonomicon
* Session-level caching for lineage data to minimize network requests
* Functions: `taxo_distance()`, `mrca()`, `distance_matrix()`, `closest_relative()`,
  `compare_lineages()`, `shared_clades()`, `is_member()`, `filter_clade()`,
  `lineage_depth()`, `check_coverage()`, `clear_cache()`

# taxodist 0.2.0

## New functions

* `taxo_cluster()`: hierarchical clustering of taxa by taxonomic distance.
* `taxo_ordinate()`: ordination (PCoA) of taxa in taxonomic distance space.
* `save_cache()`: serialises the session lineage cache to an `.rds` file.
* `load_cache()`: restores a previously saved cache, avoiding redundant network requests.
* `taxo_path()`: returns the full node-by-node path between two taxa as a
  tidy data frame, ascending from taxon A to their MRCA and descending to
  taxon B.

## Documentation

* Added a new vignette (`Statistical Applications of taxodist`) demonstrating 
  the integration of `taxodist` with `ape` (tree plotting) and `vegan` 
  (taxonomic distinctness, Mantel tests, and PERMANOVA).

## Minor improvements

* Added `vegan` to `Suggests` in `DESCRIPTION`.
* Documented the compatibility of `distance_matrix()` output with `vegan` 
  functions (`taxondive()`, `mantel()`, `adonis2()`).
* Documented the conversion of `taxo_cluster()` results into `phylo` objects 
  using `ape::as.phylo()`.

## Bug fixes

* Fixed incorrect MRCA computation caused by unnamed crown nodes (`[crown]`)
  being matched across different lineages as if they were the same ancestor.
* Fixed parsing of Taxonomicon rank prefixes (`Cohort`, `Subcohort`, 
  `Magnorder`, `Grandorder`, `Parvorder`, `Legion`) that were being retained 
  as bare rank names instead of the actual clade names (e.g., `Placentalia`, 
  `Boreoeutheria`, `Galloanserae`).
  
# taxodist 0.3.0

## New features
* `taxo_search()`: Added a new interactive search function that queries The Taxonomicon and         returns a tidy data frame of all available IDs, ranks, and authors for a given taxon name.
* Direct ID Support: `get_lineage()` and all distance functions (e.g.,                             `taxo_distance()`, `distance_matrix()`) now accept Taxonomicon numeric IDs. This                 provides a fallback for computing distances when homonyms or historical ranks cannot be          disambiguated by name alone.

## Network Handling
* Added a 30-second timeout to all HTTP requests to prevent the R session from hanging             indefinitely when The Taxonomicon servers are overloaded.
* Network failures, offline servers, or bad HTTP statuses now immediately emit a clear,            informative warning to the user rather than failing silently.

## Bug fixes
* Extended rank-prefix filter to remove additional bare rank tokens that were
  being retained as spurious lineage nodes: `Subgenus`, `Section`, `Division`,
  `Subdivision`, `Supercohort`, `Infracohort`, `Subsection`, `Candidatus`,
  `Parvphylum`, `Branch`, and `Go to` (a navigation artefact from The
  Taxonomicon page layout).
* Duplicate lineage nodes originating from data-quality issues in The
  Taxonomicon (e.g. `Uropygi` appearing twice in Thelyphonida, `Myxomycetes`
  appearing twice in Physarum) are now collapsed to a single occurrence.
  A warning is emitted when deduplication occurs so the user is aware of the
  upstream data issue.
* `get_taxonomicon_id()` now collects all biological matches for a taxon name
  before returning, and emits a warning when multiple valid biological entries
  are found in The Taxonomicon. This surfaces homonym ambiguity (e.g. `Nereis`
  matching both a polychaete worm and a butterfly genus) that was previously
  silent.
* `get_taxonomicon_id()` now properly follows taxonomic redirects and removes interface            noise (`N|T|P...`) from warnings.
* When multiple biological entries are found (e.g. `Bacteria`), the warning now lists all          available numeric IDs without duplicates, allowing users to make an informed choice.
* Made lineage parsing more robust by strictly truncating any philosophical or pre-basal           nodes (e.g. `organisms`) appearing before `Biota`.
* Added validation to `get_lineage_by_id()` to silently return `NULL` for non-numeric              strings, preventing upstream server fallback errors.
* Fixed a lineage parsing issue where the parent `Genus` was erroneously truncated from            species-level queries. Distances and Most Recent Common Ancestors (MRCAs) between congeneric     species are now computed accurately.
* Fixed an issue where taxonomic author names enclosed in double quotes (e.g., `"Redtenbacher,     1906"`) were evading the lineage cleaning pipeline and being erroneously retained as part of     the clade name.

# taxodist 0.4.0

## New features

* `cache_info()`: inspects the current session cache, reporting the number of
  cached lineages and IDs, total memory used, and the names of all taxa whose
  lineages are stored. Returns a named list invisibly for programmatic use.
* `focal_distances()`: computes taxonomic distances from a single focal taxon
  to all members of a community vector. Returns a sorted data frame with
  columns `taxon`, `distance`, `mrca`, and `mrca_depth`, making it easy to
  identify the closest and most distant relatives of a focal species in a
  community context.

## Bug fixes

* Fixed a lineage parsing bug where taxa with `Subphylum` and `Infraphylum`
  rank prefixes (e.g., Craniata, Vertebrata) were being incorrectly discarded.
  The dagger symbol (`â€ `) is now stripped before rank prefixes are removed,
  ensuring that prefixed names like `Subphylum â€  Craniata` are correctly
  parsed to `Craniata` rather than falling through as bare rank tokens.
  `Subphylum` and `Infraphylum` have been removed from `bare_ranks` accordingly.
* Fixed parsing of `auct.` author annotations (e.g., `Subphylum Craniata auct.`)
  that were preventing rank-prefixed names from being correctly cleaned.
* Fixed intermediate clades being silently dropped from lineages when their
  author strings contained ampersands, hyphens (e.g., Cavalier-Smith), or
  trailing commas without a year (e.g., `Romeriida Gauthier,`). The author
  removal pipeline now handles these patterns correctly.
* Fixed a bug where the dagger extinction marker (`â€ `) appearing between a
  rank prefix and a taxon name (e.g., `Family â€  Dromaeosauridae`) caused the
  taxon to be lost entirely. Dagger removal now precedes all other cleaning
  steps.
  
# taxodist 0.5.0

## New features

* `taxobase`: Added a built-in reference dataset containing 50 taxonomic clades. 
   The dataset includes pre-computed distance matrices, lineage paths, search 
   outputs, and coverage vectors. It acts as a complete offline fallback, allowing 
   package examples, vignettes, and unit tests to run instantly without requiring 
   a network connection to The Taxonomicon.

## Bug fixes

  * Fixed a bug where any taxon whose name contains the substring "planet" (e.g.               *Periplaneta*) was incorrectly discarded by the astronomical homonym filter in               `get_taxonomicon_id()` and `taxo_search()`. The filter now uses word boundaries              (`\bplanet\b`) so that genus names containing "planet" as an infix are no longer mistakenly   treated as non-biological entries.
  * Fixed a lineage parsing bug affecting genera whose Taxonomicon page does not link back to   the genus itself (e.g. *Periplaneta*, which only links to its constituent species). The      lineage is now correctly truncated before child species entries, and the genus name is       appended if absent.
  * Added `"Epifamily"` to the bare rank token filter so that unprefixed rank labels are not   retained as spurious lineage nodes.
  * Fixed a lineage parsing bug where the superscript type-marker `áµ€` (U+1D40) immediately     following a taxon name prevented word-boundary matching in the cutoff search, causing the    lineage to overshoot the target node and incorrectly include descendant taxa as ancestors.   This silently affected any type genus or type species (i.e. the majority of genera), and     was particularly visible in deep clades such as *Dinosauria* where several child clades      were being parsed as ancestor nodes. Higher-rank taxa (clades, orders, families â€” anything   above genus level) were disproportionately affected.
  * Fixed a lineage parsing bug where navigation header text prepended to the                  `#divPageContent` block could contain the target taxon name (e.g. in a cited reference       title), causing the lineage cutoff to land in the junk header rather than the actual         taxonomic tree. Affected taxa received a garbage two- or three-line lineage and were         silently discarded by the `"Biota"` membership check in `get_taxonomicon_id()`.              *Drosophila* (the fly genus, ID 28940) was one such case.

# taxodist 0.6.0

## Breaking changes

* The distance definition is now a proper ultrametric. Distance is zero only
  when two complete lineages identify the same hierarchy node. Distinct
  ancestor-descendant pairs now receive `1 / depth(MRCA)` instead of zero.
  Use `is_member()` or `taxo_path()` when the question concerns clade
  membership or containment rather than distance between nodes.
* Package terminology now consistently describes the measure as a taxonomic
  hierarchy distance rather than a phylogenetic distance.

## Data and documentation

* `taxobase` is now distributed as a single documented list with provenance
  metadata, a compact reference distance matrix, and an offline matrix used to
  build the statistical applications vignette reproducibly.
* Added a methodological vignette defining the distance, demonstrating its
  ultrametric property, and documenting its assumptions and limitations.
* Revised the introduction and statistical applications vignettes to remove
  stale hand-written numerical output and distinguish taxonomic dendrograms
  from inferred phylogenetic trees.
* Added a package citation for taxodist and a separate citation for The
  Taxonomicon data source.

## Bug fixes and robustness

* MRCA detection now uses only the continuous common lineage prefix, preventing
  repeated names after divergence from being mistaken for shared ancestry.
* `is_member()` now performs exact, case-insensitive matching and treats regular
  expression characters literally.
* `taxo_path()` now correctly handles identical taxa, ancestor-descendant pairs,
  path direction, lineage depths, and pairs with no common ancestor.
* Empty and single-taxon inputs are handled safely by distance matrices,
  clustering, ordination, heatmaps, closest-relative queries, and focal
  distances. Ordination also reduces `k` when required by sample size.
* Clustering, ordination, and heatmaps now detect `NA` and infinite distances
  and return informative fallback objects instead of failing downstream.
* `load_cache()` validates cache structure, names, and value types before
  modifying the active cache.

# taxodist 0.7.0

## Performance

* Reused a persistent `requests.Session` across Taxonomicon searches and
  lineage retrievals. This enables HTTP connection pooling without changing
  resolution, parsing, caching, timeout, or public API behavior.
* Added a numeric-only pairwise path for `distance_matrix()`, avoiding one
  detailed result dictionary allocation per taxon pair.
* Cached final name-resolved lineages so warm matrix construction no longer
  repeats name filtering and regular-expression work.

## Compatibility and validation

* Preserved public return types and the continuous-prefix MRCA distance
  semantics shared with R and Julia.
* Added regression tests for valid and invalid resolved-lineage caches, quiet
  search paths, structured HTML edge cases, and optimized matrix construction.
* The test suite now reports complete statement and branch coverage.

# taxodist 0.8.0

## Auditable name resolution

* Added `taxo_resolve()` with explicit `resolved`, `ambiguous`, `unresolved`,
  and `retrieval_error` statuses, candidate tables, selected IDs, lineages,
  and lineage depths.
* Added explicit `warn`, `first`, and `error` ambiguity policies and direct
  numeric-ID resolution.
* Added `taxo_from_lineages()` for curated, frozen, unpublished, or fully
  offline classifications.
* `distance_matrix()` now accepts `TaxodistResolution` objects and reuses their
  stored lineages without network requests.

## Portable analysis bundles

* Added `TaxodistBundle`, `taxo_bundle()`, `write_taxodist_bundle()`, and
  `read_taxodist_bundle()` using the same version 1.0 JSON schema as R.
* Bundles preserve resolution records, candidate decisions, lineages,
  distances, metric definition, software metadata, and source provenance.
* Missing distances use JSON `null`; disconnected distances use the explicit
  strings `"Infinity"` and `"-Infinity"`.
* Bundle validation checks fields, statuses, candidate counts, lineage depths,
  selected candidates, matrix labels, symmetry, and agreement between stored
  matrices and stored lineages.
* `distance_matrix()` accepts a validated bundle and returns its stored matrix
  without retrieval or recomputation.


# taxodist 0.9.0

This release mirrors taxodist 0.9.0 for R. See `PORTING-0.9.0.md` for the
correspondence between the three implementations.

## Bug fixes

* `taxo_resolve()` now truncates each selected lineage at the queried taxon
  exactly as `get_lineage()` does. Previously it stored the raw page lineage,
  so for genera whose page does not list the genus itself (e.g.
  *Periplaneta*) the lineage stopped at the family and
  `distance_matrix(taxo_resolve(x))` could differ from `distance_matrix(x)`.
* Cleaned and uncleaned lineages are cached separately (`lin_<id>` and
  `rawlin_<id>`). Previously `get_lineage_by_id(id, clean=False)` poisoned the
  cache for later calls with `clean=True`. One request now fills both entries.
* Taxon names are normalized before lookup (surrounding whitespace removed,
  repeated spaces collapsed) and the queried name is located in the lineage
  case-insensitively. `get_lineage("tyrannosaurus")` no longer appends a
  spurious extra node.
* `taxo_heatmap()` accepts `cmap` and `annot` without raising "got multiple
  values for keyword argument", accepts resolutions and bundles, and has
  explicit `verbose` and `progress` arguments.
* `cache_info()` reports the names of cached taxa in `taxa` and their IDs in
  a new `ids` entry; it previously listed only the IDs.
* `get_lineage_by_id()` and `get_lineage()` raise `TypeError` for a
  collection of several IDs or names instead of silently returning `None`.
* `focal_distances()` reports the terminal lineage node as the MRCA of a
  community member identical to the focal taxon.
* The User-Agent header and the bundle `software.version` field now report
  the installed version instead of a hard-coded string.
* `distance_matrix()` raises `TypeError` for a single string instead of
  treating each character as a taxon name.

## Behavior changes

* `check_coverage()` returns a nullable `boolean` Series with `pd.NA` when
  The Taxonomicon could not be reached, instead of reporting such names as
  absent (`False`).
* `save_cache()` returns the path of the written file.
* Using a bundle in `distance_matrix()` validates its structure only; the
  full recomputation of every distance runs in `write_taxodist_bundle()` and
  `read_taxodist_bundle()` (`validate_taxodist_bundle(bundle,
  check_distances=True)`).

## Performance

* Distance matrices are computed with NumPy from integer prefix identifiers
  (each node identifies its full path from the root), replacing the
  pure-Python double loop over pairs.
* HTTP requests are retried with exponential backoff after network errors and
  server errors (5xx). Set `taxodist.fetch.MAX_TRIES` to change the number of
  attempts (default 3).
* Each candidate lineage is retrieved once while resolving a name (it was
  previously retrieved a second time during disambiguation).

## New features

* `taxo_tree()` builds a `TaxodistTree` directly from lineages: internal nodes
  are named clades, `to_newick()` exports the tree, and `cophenetic()`
  reproduces `distance_matrix()` exactly.
* `cross_distances(x, y)` computes the rectangular matrix between two sets of
  taxa.
* `compare_bundles(old, new)` reports which taxa changed status, identifier,
  or lineage between two bundles and which distances changed. JSON paths are
  accepted directly.
* `taxo_resolve()` and `taxo_bundle()` gain `within`, which restricts
  candidates to a clade (e.g. `within="Animalia"`).
* `save_cache()` and `load_cache()` default to a persistent per-user cache
  file (`TAXODIST_CACHE_DIR` overrides the directory).

## Tests

* New test modules cover resolution, vectorized matrices, trees, bundle
  comparison, and the persistent cache; coverage remains complete.

# taxodist 1.0.0

First stable release, matching taxodist 1.0.0 for R. The default distance
metric, the other metrics, and the bundle format (schema 1.1) are now stable:
later 1.x releases will keep their definitions and continue to read bundles
written by this version.

## New features (ported from the R package)

* **Ranks.** The rank of every lineage node (e.g. `"Kingdom"`, `"Clade"`,
  `"Superfamily"`, `"Genus"`) is read from The Taxonomicon and cached with
  the lineage (`ranks_<id>` / `rawranks_<id>`). The new `lineage_ranks()`
  returns a DataFrame with columns `node`, `rank` (None when unranked), and
  `depth`. `taxo_resolve()` results gain a `ranks` column, and
  `taxo_from_lineages()` accepts user-supplied ranks through `ranks=`.
* **Distance metrics.** `taxo_distance()`, `distance_matrix()`,
  `cross_distances()`, `closest_relative()`, `focal_distances()`,
  `taxo_heatmap()`, and `taxo_bundle()` gain a `metric` argument, also
  accepted by `taxo_cluster()` and `taxo_ordinate()` through `**kwargs`:
  `"reciprocal"` (default, unchanged), `"path"`, `"wu_palmer"`, and
  `"ranked"` (half the path through the standard Linnaean ranks, configurable
  with `taxodist.distance.RANK_LEVELS`; Clarke and Warwick's step weights).
  Matrices record the metric in `DataFrame.attrs["metric"]` (the R `dist`
  `"method"` attribute); `taxo_distance()` results gain a `metric` entry,
  which `print_taxodist_result()` shows.
* **Taxonomic distinctness.** `taxo_distinctness()` computes Î”, Î”*, Î”+, Î›+,
  and SÎ”+ for one or more samples; `taxo_distinctness_test()` compares Î”+ and
  Î›+ of a sample with random draws from a master list (`seed=` for
  reproducibility) and returns a `TaxodistDistinctnessTest`;
  `print_taxodist_distinctness()` prints either result. Values equal R's
  `taxo_distinctness()` (and `vegan::taxondive()`).
* `taxonomicon_available()` reports whether The Taxonomicon can be reached,
  with a short timeout, as in R.
* **Bundle schema 1.1.** Bundles record the metric (and, for `"ranked"`, its
  `rank_levels`) and the `lineage_ranks` of every taxon (null for unranked
  nodes and missing lineages). Distances are verified with the stored
  metric. Schema 1.0 bundles are still read and must use the reciprocal
  metric. Bundles written by Python are read by R and vice versa for every
  metric.

## Breaking changes: lineage parsing

* Lineages are now read from the structure of The Taxonomicon page instead of
  its text. Each node's name is taken from the page's own markup for the
  scientific name, so author strings, rank labels, extinction and type
  markers, and vernacular names can no longer leak into, or remove, nodes.
  Previously many lineages contained malformed nodes such as
  `"Passeres (C."`, `"Delphinida de"`, or `"Alismatales R.Br. ex"`; because
  these contained spaces, name-based queries silently dropped them, so lineage
  depths, and therefore distances, differed from the classification and from
  ID-based queries. Some clades were also lost entirely (for example
  `Terrestrornithes` in passerine birds), taxa whose page row is labelled
  `[plesion]` or `Anamorph genus` were recorded under that label, and the `â€¡`
  marker was not removed. **Distances computed with this version can differ
  from earlier versions.** The parser is identical to the R implementation and
  is checked against the same trimmed TaxonTree fixtures
  (`tests/fixtures/expected_lineages.json`).
* Species are now recorded as nodes of their subspecies, and subgenera
  (`"Genus (Subgenus)"`) as nodes of their species, when they appear in the
  lineage of a name-based query.
* Pages without the structured hierarchy block are still parsed from text,
  now by extracting the scientific name at the start of each line rather than
  by deleting author strings. The `[crown]`/`[plesion]`/`[stem]` prefix and
  rank prefixes use exactly the same rank list as R (a rank must be followed
  by whitespace), and the cut-off at the page's own taxon is a
  case-sensitive whole-word match, as in R (it was case-insensitive).
* The `taxobase` reference dataset was rebuilt from the R package with the new
  parser.

## Bug fixes

* Taxon names containing regular-expression metacharacters, notably
  parentheses in subgenus names such as `"Microtus (Agricola)"`, are matched
  literally, and whole-word matching (ID lookup, `taxo_resolve()`, the text
  parser) uses Unicode-aware lookarounds instead of `\b`, so it no longer
  fails next to punctuation.
* `taxo_resolve()` reports a name whose candidates were all retrieved but are
  not biological (for example astronomical objects) as `"unresolved"` instead
  of `"retrieval_error"`; `"retrieval_error"` now means that a candidate
  lineage could not be retrieved.
* When a name has several biological entries, entries marked as invalid,
  rejected, nude, or illegitimate names (`nom. inval.`, `nom. rej.`,
  `nom. nud.`, `nom. illeg.`) are considered only after the others, in both
  `get_taxonomicon_id()` and `taxo_resolve()`.
* `load_cache()` discards lineages from cache files written by earlier
  versions (with a warning) and keeps their taxon IDs. `save_cache()` records
  the parser version under `"meta_parser_version"`; the key never enters the
  session cache.
* Search results are parsed exactly as in R: the row text is concatenated
  without separators, only links whose class is exactly `Valid` are used, the
  astronomical filter no longer includes the extra word `astronomy`, and the
  `N|T|P|R|B|L` prefix is removed only in its exact form. Candidate
  descriptions are therefore identical in both implementations.

## Python-specific fixes

* `taxo_cluster()` and `taxo_ordinate()` no longer treat a `TaxodistResolution`
  (a `DataFrame` subclass) as a distance matrix; resolutions and bundles are
  passed through `distance_matrix()`, as in R.
* `get_lineage()` and `get_lineage_by_id()` return copies of cached lineages
  and cache copies of fetched ones, so modifying a returned list no longer
  corrupts the cache. `distance_matrix(bundle)` returns a copy of the stored
  matrix.
* `check_coverage()`, `closest_relative()` (candidates), `focal_distances()`
  (community), and `filter_clade()` treat a single string as one taxon instead
  of iterating over its characters, and accept generators.
* `get_lineage()` and `get_lineage_by_id()` treat integral numbers, including
  `50841.0` and NumPy scalars, as Taxonomicon IDs (`"50841"`), as R does.
* `is_member()` and `filter_clade()` raise `TypeError` for a clade that is not
  a string; `is_member(taxon, None)` previously matched a node named `"None"`.
* `distance_matrix()`, `cross_distances()`, and `taxo_tree()` reject
  dictionaries, as R rejects lists.
* `focal_distances()` always returns `mrca_depth` as a nullable `Int64`
  column. `print_focal_distances()` is exported.
* `plot_taxodist_cluster()` shows the linkage method in its subtitle by
  default; `taxo_cluster()` records it under `"method"`.
* `pd.concat()` of resolutions keeps `source` and `source_url` when all inputs
  agree (and the earliest `retrieved_at`), and leaves them unset otherwise.
  `taxo_bundle()` assumes The Taxonomicon for a resolution without a source
  only when every ID is a Taxonomicon ID (the R default); otherwise it raises
  an error instead of mislabelling the provenance.

## Network

* Consecutive requests to The Taxonomicon are spaced by at least
  `taxodist.fetch.MIN_INTERVAL` seconds (default 0.25; the R option is
  `taxodist.min_interval`), so large batches do not overload the server. Set
  it to 0 to disable.

## Packaging

* matplotlib and seaborn are imported only by the plotting functions and moved
  to the optional `plot` extra (`pip install "taxodist[plot]"`). SciPy remains
  a core dependency because `taxo_cluster()` uses it; it is also imported
  lazily.
* The bundle JSON schema (`taxodist/schema/taxodist-bundle-v1.schema.json`) is
  now included in the package.
* The GPL-3 license text is shipped as `LICENSE` and declared with PEP 639
  metadata (`license = "GPL-3.0-or-later"`, `license-files`); this requires
  setuptools >= 77.
* The version is defined once, in `taxodist/_version.py`. Python 3.8 is no
  longer supported.

# taxodist 1.1.0

## New taxonomic sources (ported from the R package)

* `taxo_resolve()` and `taxo_bundle()` gain a `source` argument. Besides
  The Taxonomicon (`"taxonomicon"`, the default), lineages can be retrieved
  from the Open Tree of Life reference taxonomy (`"ott"`) and the NCBI
  Taxonomy (`"ncbi"`), through their public APIs. The resulting resolutions
  work with every function that accepts one: `distance_matrix()`,
  `cross_distances()`, `taxo_tree()`, `taxo_bundle()`, and, through the
  matrix, `taxo_distinctness()`. Identifiers carry a source prefix
  (`"ott:770309"`, `"ncbi:9606"`), ranks are recorded in the same form as for
  The Taxonomicon, and the resolution (`.source`, `.source_url`) and its
  bundles record the source and, for the Open Tree Taxonomy, its version.
  Requests to each source are spaced independently; NCBI requests are spaced
  by at least 0.4 s, within its limit of three per second (0.12 s with an API
  key, set in the `NCBI_API_KEY` environment variable or
  `taxodist.sources.NCBI_API_KEY`), and refused requests (HTTP 429) are
  retried after a pause, like server errors; other client errors are final.
* `taxo_sources()` lists the supported sources with their licence and
  citation.
* `compare_sources()` resolves the same taxa in several sources and reports
  the lineage depth of every taxon in each, and the agreement between their
  distance matrices (Spearman correlation and Mantel permutation test, with
  `seed=` for reproducible permutations), i.e. how much an analysis depends
  on the classification it is based on. Printing the result shows a summary.
* The resolutions of both sources are checked against shared fixtures of real
  API responses (`tests/fixtures/sources/`, with the expected resolutions
  generated by R).

## Community analyses (ported from the R package)

* `taxo_dissimilarity()` computes the taxonomic dissimilarities Gamma+ and
  Theta+ of Clarke, Somerfield and Chapman (2006) between samples, returned
  as a square matrix (`attrs["method"]`, `attrs["metric"]`) for ordination,
  clustering, or PERMANOVA. On a flat classification they reduce to the
  presence/absence Sorensen (Bray-Curtis) and Kulczynski dissimilarities,
  which the tests verify.
* `taxo_ses()` computes the standardized effect sizes of the mean pairwise
  distance (NRI) and the mean nearest-taxon distance (NTI) of Webb et al.
  (2002) on taxonomic distances, under a species-pool null model or the
  independent swap, optionally weighted by abundance as in the picante
  package; `print_taxodist_ses()` prints it with its settings. Pass `seed=`
  for reproducible results (the random draws are not identical to R's).
* A shared fixture (`expected_community.json`, generated by R) checks the
  dissimilarities, MPD, and MNTD.

## Name resolution

* A candidate nested in another candidate of the same name, such as the
  nominotypical subgenus *Mus (Mus)* inside the genus *Mus*, is no longer
  counted as a homonym, in `taxo_resolve()` and in name-based functions
  (`get_taxonomicon_id()` and everything built on it). Names such as `"Mus"`,
  `"Oncorhynchus"`, or `"Leishmania"` are therefore resolved instead of
  ambiguous, and no homonym warning is emitted for them. The lineage is
  unchanged, since it was already truncated at the queried name.

## Performance

* `distance_matrix()` and `cross_distances()`, and therefore `taxo_cluster()`,
  `taxo_ordinate()`, `taxo_heatmap()`, `taxo_bundle()`, and
  `taxo_distinctness()`, compute common-ancestor depths with a sorted index of
  the lineages, as in R: in lexicographic order, the common prefix of two
  lineages is the minimum of the common prefixes of the neighbouring lineages
  between them, so the depths from one taxon to all others take two
  cumulative minima. Results are identical; a matrix of 5000 taxa is about
  4 times faster (3.7 s to 0.9 s).

## Bug fixes

* Taxon names are normalized with Unicode whitespace (the no-break space, the
  thin space, and the other characters of R's `[\h\v]`) as well as ASCII
  whitespace: leading and trailing runs are removed and inner runs become one
  space.
* A shared fixture (`expected_text_fallback.json`, generated by R) checks that
  the plain-text fallback parser gives the same raw lineages and ranks in the
  three implementations.

## Behavior changes

* `metric` must be a single string; lists, tuples, arrays, `None`, and numbers
  raise a `TypeError` with the same message in every function, as in R.
* `compare_bundles()` reports the metric of each bundle (`metric_old`,
  `metric_new`) and whether it changed (`metric_changed`, also when the
  `"ranked"` metric uses different rank levels). Printing the comparison (its
  `str()` and `repr()`) warns when the distances are not comparable.
* The HTTP user agent follows the format shared by the three implementations:
  `taxodist/<version> (Python; +https://taxodist.github.io)`
  (`taxodist.fetch.USER_AGENT`).
* `taxo_bundle()` labels a resolution without a source as coming from The
  Taxonomicon, whatever its IDs, as R does. Version 1.0.0 raised an error when
  the IDs were not Taxonomicon IDs; set `resolution.source` before bundling a
  resolution from another source (for example after `pd.concat()` of
  resolutions from different sources).

## Python-specific fixes

* `taxo_cluster()` reproduces R's `stats::hclust()` exactly. SciPy's
  `linkage()` broke ties differently, gave different heights for `"median"`
  and `"centroid"`, and rejected `"ward.D"`, `"ward.D2"`, and `"mcquitty"`.
  The clustering is now a port of R's Fortran routines (`HCLUST`, `HCASS2`),
  so merges, heights, and leaf order equal R's for all eight methods,
  including tied distances. Method names are matched as in R (`"ward"` means
  `"ward.D"`, unique abbreviations are accepted) and `"method"` holds the full
  name. `"hclust"` is still a SciPy linkage matrix, whose dendrogram has R's
  leaf order; the result also contains R's `"merge"`, `"height"`, and
  `"order"`, and the `"labels"`. Heights of `"median"` and `"centroid"`
  clusterings can decrease, as in R.
* `closest_relative()` and `focal_distances()` keep the input order of tied
  distances (a stable sort, as R's `order()`).
* The package defines `__all__`, listing the public API.

## Packaging

* The source distribution contains the complete test suite (`conftest.py`
  and `tests/fixtures/`, previously left out, so the tests in the sdist could
  not run), `NEWS.md`, and `CITATION.cff`. The wheel is unchanged: the
  fixtures are not needed at run time.
* The `test` extra installs `jsonschema`, so the bundle-schema tests are no
  longer skipped in CI.

## Documentation

* The README and the package docstring describe the three taxonomic sources
  (how to choose one with `source=`, identifier prefixes, request limits and
  the NCBI API key, `compare_sources()`), the community functions, and cite
  The Taxonomicon, the Open Tree Taxonomy, and the NCBI Taxonomy. The
  docstrings of the name-based functions state that names are looked up in
  The Taxonomicon and point to `taxo_resolve(source=...)` for the others.

# taxodist 1.2.0

## Fuzzy matching and checklists

* `taxo_resolve()` gains `fuzzy=` and `max_distance=` (as in the R package).
  With `fuzzy=True`, names that the source does not know are matched
  approximately, so misspelled names (`"Homo sapiem"`) are resolved, for the
  sources but The Taxonomicon (which raises `ValueError`): `"ott"`, `"gbif"`,
  `"worms"` and `"irmng"` through their own services, the others by having the
  GBIF Backbone propose the corrected name, which the source then looks up
  exactly. With an NCBI taxdump set (offline), `source="ncbi"` matches
  approximately by itself, with no network: the scientific names of all taxa
  that start with the same letter and have a similar length are compared
  (ignoring case). Only candidates at most `max_distance` (default 2) edits from
  the name asked (insertions, deletions and substitutions, ignoring case) are
  accepted, which keeps out the higher taxa and unrelated names that the
  services also return. The names matched this way are in the `.fuzzy`
  attribute of the resolution (columns `input`, `matched`, `distance`; empty
  when none was matched, `None` without `fuzzy`). Exact names are untouched.
* `taxo_checklists(query=None, limit=20)` searches the checklists of
  ChecklistBank (World Flora Online, Species Fungorum, ...) so that their `key`
  can be set in `taxodist.sources.COL_DATASET` to resolve names in them.
* `taxodist.col_dataset` accepts short names: "wfo","fungorum","lpsn","unite" (DNA-based fungal species, CC BY), "algaebase" (2021 release, CC BY-NC), "ioc" (IOC World Bird List), "clements" (eBird/Clements), "mdd" (mammals), "reptiles", "fishbase", "eschmeyer" (Catalog of Fishes), "ictv" (virus species), "osf" (Orthoptera Species File), "nemys" (nematodes) and "spiders" (World Spider Catalog), "ants" (AntCat), "odonata", "collembola", "forams", "ostracoda", "plecoptera" and "mollusca" (MolluscaBase). In Python the setting is `taxodist.sources.COL_DATASET` (or `TAXODIST_COL_DATASET`); the names are case-insensitive.
* Opt-in live integration tests (`tests/test_live.py`) ask every source about
  well-known taxa; they run only with `TAXODIST_LIVE_TESTS=1` (see the README).
* The shared test fixtures were synchronised with the R package.

## New taxonomic sources

* `taxo_resolve()`, `taxo_bundle()`, `compare_sources()`, and `taxo_sources()`
  support three more sources, as in the R package: `source="gbif"` (the GBIF
  Backbone Taxonomy), `source="col"` (the Catalogue of Life, through
  ChecklistBank), and `source="worms"` (the World Register of Marine
  Species). Identifiers carry the prefixes `"gbif:"`, `"col:"`, and
  `"worms:"`; the prefix is optional for the numeric GBIF and WoRMS
  identifiers, but Catalogue of Life identifiers are alphanumeric and always
  need `"col:"` (otherwise the input is a name).
* Synonyms resolve to their accepted taxon. GBIF and Catalogue of Life
  lineages start at a synthetic `"Biota"` root; WoRMS is rooted at `"Biota"`.
  The source name records the GBIF backbone publication date and the
  Catalogue of Life release, whose DOI is the source URL. Pin a Catalogue of
  Life release with `taxodist.sources.COL_DATASET` (or the
  `TAXODIST_COL_DATASET` environment variable; R: option
  `taxodist.col_dataset`).
* Three more sources, as in the R package: `source="itis"` (the Integrated
  Taxonomic Information System, through its Solr service; whole scientific
  names only; identifiers `"itis:<tsn>"`), `source="inat"` (the iNaturalist
  taxonomy; inactive taxa resolve to their replacements and are dropped
  when they have none; requests are spaced by at least one second;
  `"inat:<id>"`), and `source="pbdb"` (the Paleobiology Database, with
  unranked clades; PBDB's root `"Life"` is replaced by the synthetic
  `"Biota"`; `"pbdb:<id>"`). Their lineages start at `"Biota"`.
  Unexpected answers (wrong types, missing fields, a body without the
  expected container) are failed requests (`"retrieval_error"`).
* `source="gtdb"` (the Genome Taxonomy Database, Parks et al. 2022; bacteria
  and archaea), as in the R package. GTDB's name search is by substring and
  truncated, so each name is looked up directly as a genus, family, order,
  class, phylum, or domain (names with a space, as a species); an HTTP 404 is
  an absent taxon, any other failure or malformed answer is a failed request
  (`"retrieval_error"`). Identifiers are the GTDB names with their rank
  prefix (`"gtdb:g__Escherichia"`) and always need the `"gtdb:"` prefix.
  Lineages start at a synthetic `"Biota"` root; the licence is CC BY-SA 4.0.
  `taxo_sources()` now has ten rows.
* Three more sources, as in the R package, so `taxo_sources()` has 13 rows:
  `source="irmng"` (the Interim Register of Marine and Nonmarine Genera,
  which runs on the same Aphia API as WoRMS, now shared by both sources;
  `"irmng:<id>"`; synonyms resolve to their accepted taxon; rooted at
  `"Biota"`), `source="bold"` (the taxonomy of the Barcode of Life Data
  System, through its v4 taxonomy API; the division of the taxon is added
  below a synthetic `"Biota"` root, without a rank; a cycle in the tree is a
  failed lineage; `"bold:<id>"`), and `source="wikidata"` (taxon items read
  with the Wikidata Query Service; unranked clades, the rank "clade" is no
  rank; of several parents the lowest item number is followed; requests are
  spaced by at least one second; identifiers `"wikidata:Q<n>"` always need
  their prefix). Malformed answers are failed requests
  (`"retrieval_error"`).
* Offline NCBI Taxonomy, as in the R package: when the environment variable
  `TAXODIST_NCBI_TAXDUMP` (checked first) or `taxodist.sources.NCBI_TAXDUMP`
  names a taxdump (a directory with `nodes.dmp`, `names.dmp`, and optionally
  `merged.dmp`, or `taxdump.tar.gz`/`.tgz`/`.zip`), `source="ncbi"` is
  answered from it: no network, no rate limit, identical lineages (merged
  identifiers answer with the taxon they were merged into; chains that do not
  reach the root are not lineages), names matched case-insensitively with
  the scientific name first (at most 50 candidates). The source name is
  `"NCBI Taxonomy (taxdump YYYY-MM-DD)"`, with the modification date of
  `nodes.dmp`. The index is built once per file version (about 15 s and a peak of 1.5 GB
  of memory for the complete dump) and names are found by binary search.
* Unranked nodes (`"UNRANKED"`, `"unranked"`) of any source have no rank.
* `taxo_sources()` lists nine sources.

## Speed

* `taxo_from_lineages()` and the construction of resolutions validate the
  distinct nodes once instead of every node of every lineage, and building a
  matrix from user lineages avoids per-row pandas overhead.

* The pairwise step of `distance_matrix()`, `cross_distances()`, and the
  functions built on them has an optional compiled kernel
  (`taxodist/_pairwise.c`, a plain C extension that mirrors `src/pairwise.c`
  of the R package and reproduces the NumPy results bit for bit): about five
  times faster for 1,000 to 4,000 taxa (4,000 taxa: about 90 ms instead of
  450 ms). It is built when a C compiler is available at installation time
  (`optional=True`: without a compiler the installation still succeeds) and
  used automatically. **Wheels on PyPI only contain it if they are built per
  platform** (for example with cibuildwheel); a pure-Python wheel or a
  platform without a compiler silently uses the NumPy implementation, which
  gives the same values. Set the environment variable `TAXODIST_NO_EXTENSION=1`
  to force the NumPy implementation; `taxodist.distance.extension_available()`
  tells which one is in use.
* The NumPy fallback evaluates the metrics with fewer temporary arrays (about
  25% faster), and the node identifiers are built from integer codes as in
  R's `.prefix_node_ids()`.

## Name cleaning

* New `taxo_clean_names()`, ported from the R package with identical rules,
  `note` strings, and `rank` values: it reduces field names to what the
  sources can resolve (removes authorship, years, parenthesised text,
  `sp.`/`spp.`/`indet.`, qualifiers such as `cf.` and `?`, hybrid signs;
  fixes underscores and capitalisation) and returns a data frame with
  `input`, `name`, `rank`, `changed`, and `note`. `level` is `"species"`
  (default), `"genus"`, or `"infraspecific"`. It works offline and does not
  check that the name exists.
* `taxo_resolve()` has a `clean=False` argument, as in the R package. With
  `clean=True` the names are cleaned with `taxo_clean_names()` before they
  are searched (identifiers are not touched, and a name that cannot be
  cleaned is searched as written). The `input` column keeps the original
  inputs, and the `.cleaning` attribute of the resolution holds the table of
  changes. `taxo_bundle()` does not forward it, as in R.

## Standardization with the R and Julia packages

* `TAXODIST_COL_DATASET` is checked first, then
  `taxodist.sources.COL_DATASET`, then `"3LR"` (the order of the R package);
  the key must match `^[A-Za-z0-9]+$`. The NCBI API key follows
  `taxodist.sources.NCBI_API_KEY` (R: the `taxodist.ncbi_api_key` option),
  then the `NCBI_API_KEY` environment variable.
* Responses of an unexpected shape (wrong types, a missing `scientificname`,
  `parentId`, `canonicalName`, name, or classification entry) from GBIF, the
  Catalogue of Life, WoRMS, the Open Tree of Life, and NCBI count as a failed
  request: the taxon gets the status `"retrieval_error"` and nothing is
  raised. A missing `rank` is a missing rank (`None`), not an error.
* Diagnostic output (verbose messages, progress messages such as
  `Fetching N lineages...`, `Computing distances...`, `Done.`, cache
  saved/loaded notices, and `Error: Could not retrieve lineage for X`) is
  written to standard error, like R's cli messages. Results that are printed
  on purpose (`print_taxodist_result()`, `compare_lineages()`, summaries,
  bundle and comparison objects, `cache_info()`) stay on standard output.
* The error raised for `ambiguity="error"` and the warning of
  `ambiguity="warn"` use the wording of the R package.
* The p-values of the permutation tests (`taxo_distinctness_test()`,
  Mantel tests in `compare_sources()`) are not reproducible across
  languages for the same seed: Python and R use different random number
  generators.

## Dependencies

* BeautifulSoup (`beautifulsoup4`) is no longer required: the pages of The
  Taxonomicon are parsed with lxml directly, with identical results.
* SciPy is no longer required at run time: the Spearman correlation of
  `compare_sources()` uses NumPy. It remains optional for plotting
  dendrograms and for the tests.

## Fixes (ported from the R package)

* `taxo_resolve(fuzzy = True)` runs only for names the source does not know
  (a name found but outside `within` is not a misspelling) and keeps only the
  closest candidates; ties remain ambiguous.
* `taxo_resolve(clean = True)` keeps GTDB placeholders (`Escherichia coli_E`)
  and recognises identifiers such as `NCBI:9606` in any case.
* `taxo_resolve()` reports `None`/NaN in `taxa` as "taxa cannot contain
  missing or empty values", as in R.
* `taxo_clean_names()`: typographic spaces (NBSP, U+2000-U+200A, U+0085) are
  white space; names starting with a bracket, and lone `x`, `sp`, `spp`,
  `indet`, give no genus (previously `x` became `X`); trailing commas and
  semicolons are dropped; a leading or lone hybrid sign and an upper-case `X`
  between epithets are removed; the genus capital is not applied when it
  would expand (`ß`).
* The taxdump index is reloaded when `nodes.dmp`, `names.dmp` or `merged.dmp`
  are rewritten in place (test added).
* In WoRMS and IRMNG approximate matching, the distance is also measured against the
  name of the matched record (the synonym written), not only the accepted name
  it resolves to; the smaller of the two is used.
* `taxo_clean_names()` removes Markdown emphasis, reads a lone `x`/`X` before
  the genus as a hybrid sign and gives `None` ("abbreviated genus") for names
  such as `H. sapiens`.
