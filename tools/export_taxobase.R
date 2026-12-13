# Export the exact taxobase object distributed with taxodist for R to the
# JSON representation used by taxodist for Python.

export_taxobase <- function(
    r_package = "../taxodist",
    output = "taxodist/data/taxobase.json") {
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("Package 'jsonlite' is required to export taxobase.")
  }

  data_file <- file.path(r_package, "data", "taxobase.rda")
  if (!file.exists(data_file)) {
    stop(
      "Could not find the R taxobase file: ",
      normalizePath(data_file, mustWork = FALSE)
    )
  }

  environment <- new.env(parent = emptyenv())
  load(data_file, envir = environment)

  if (!exists("taxobase", envir = environment, inherits = FALSE)) {
    stop("The file does not contain an object named 'taxobase': ", data_file)
  }

  taxobase <- environment$taxobase
  required <- c(
    "taxa", "found_taxa", "coverage", "matrix", "pairwise",
    "lineage_homo", "lineage_tyrannosaurus", "closest", "filter", "search",
    "statistical_taxa", "statistical_matrix", "metadata"
  )
  missing <- setdiff(required, names(taxobase))
  if (length(missing) > 0L) {
    stop(
      "The R taxobase object is missing required fields: ",
      paste(missing, collapse = ", ")
    )
  }

  matrix_payload <- function(distance) {
    matrix <- as.matrix(distance)
    list(
      labels = rownames(matrix),
      data = unname(matrix)
    )
  }

  rows_payload <- function(data) {
    lapply(seq_len(nrow(data)), function(i) {
      as.list(data[i, , drop = FALSE])
    })
  }

  payload <- list(
    taxa = unname(taxobase$taxa),
    found_taxa = unname(taxobase$found_taxa),
    coverage = as.list(taxobase$coverage),
    matrix = matrix_payload(taxobase$matrix),
    pairwise = unclass(taxobase$pairwise),
    lineage_homo = unname(taxobase$lineage_homo),
    lineage_tyrannosaurus = unname(taxobase$lineage_tyrannosaurus),
    closest = rows_payload(taxobase$closest),
    filter = unname(taxobase$filter),
    search = rows_payload(taxobase$search),
    statistical_taxa = unname(taxobase$statistical_taxa),
    statistical_matrix = matrix_payload(taxobase$statistical_matrix),
    metadata = unclass(taxobase$metadata)
  )

  dir.create(dirname(output), recursive = TRUE, showWarnings = FALSE)
  jsonlite::write_json(
    payload,
    path = output,
    auto_unbox = TRUE,
    dataframe = "rows",
    matrix = "rowmajor",
    pretty = TRUE,
    # 17 significant digits round-trip every double exactly, so the Python
    # and Julia copies hold the same distances as R's taxobase.
    digits = I(17),
    na = "null"
  )

  written <- normalizePath(output, winslash = "/", mustWork = TRUE)
  message("Exported taxobase to: ", written)
  invisible(written)
}

# Running this file with Rscript uses command-line arguments. When the file is
# sourced in R or RStudio, only the function above is defined, so the caller can
# provide unambiguous absolute Windows paths explicitly.
if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  export_taxobase(
    r_package = if (length(args) >= 1L) args[[1]] else "../taxodist",
    output = if (length(args) >= 2L) {
      args[[2]]
    } else {
      "taxodist/data/taxobase.json"
    }
  )
}