# Reference output of R's stats::hclust() for tests/fixtures/hclust_r.json.
# Run with the R package sources available (path below):
#   Rscript tools/make_hclust_fixture.R tests/fixtures/hclust_r.json
# (add a second argument "big" for a larger, non-fixture verification set).
# Doubles are written in hexadecimal ("%a") so they are read back exactly.
suppressMessages(pkgload::load_all("../taxodist", quiet = TRUE))
args <- commandArgs(trailingOnly = TRUE)
out_file <- args[[1]]
big <- length(args) > 1 && args[[2]] == "big"

methods <- c("ward.D", "single", "complete", "average", "mcquitty",
             "median", "centroid", "ward.D2")
hex <- function(x) sprintf("%a", x)

random_lineages <- function(n, depth = 7, branching = 2) {
  out <- lapply(seq_len(n), function(i) {
    len <- sample(2:depth, 1)
    path <- sample(seq_len(branching), len, replace = TRUE)
    c("Biota", vapply(seq_len(len), function(d)
      paste0("N", paste(path[seq_len(d)], collapse = "")), character(1)))
  })
  names(out) <- paste0("t", seq_len(n))
  out
}

symmetric <- function(values, n) {
  m <- matrix(0, n, n)
  m[lower.tri(m)] <- values
  m + t(m)
}

cases <- list()
add_case <- function(name, d, lineages = NULL, metric = NULL) {
  m <- as.matrix(d)
  n <- nrow(m)
  results <- list()
  for (method in methods) {
    h <- stats::hclust(d, method = method)
    results[[method]] <- list(
      merge = unname(h$merge),
      height = hex(h$height),
      order = h$order
    )
  }
  cases[[length(cases) + 1L]] <<- list(
    name = name,
    labels = if (is.null(attr(d, "Labels"))) paste0("x", seq_len(n)) else attr(d, "Labels"),
    dist = unname(apply(m, 1, hex)),
    lineages = lineages,
    metric = metric,
    results = results
  )
}

set.seed(20261124)
if (!big) {
  for (n in c(2, 3, 7, 20)) {
    add_case(paste0("uniform_", n), stats::as.dist(symmetric(runif(n * (n - 1) / 2), n)))
  }
  add_case("ties_1to3_15", stats::as.dist(symmetric(sample(1:3, 105, TRUE), 15)))
  add_case("ties_1to5_20", stats::as.dist(symmetric(sample(1:5, 190, TRUE), 20)))
  add_case("all_equal_6", stats::as.dist(symmetric(rep(2, 15), 6)))
  add_case("euclidean_12", stats::dist(matrix(rnorm(36), 12)))
  for (spec in list(list("path", 20), list("reciprocal", 16), list("wu_palmer", 12))) {
    lin <- random_lineages(spec[[2]])
    d <- distance_matrix(taxo_from_lineages(lin), progress = FALSE, metric = spec[[1]])
    add_case(paste0("lineages_", spec[[1]]), d, lineages = lin, metric = spec[[1]])
  }
} else {
  for (rep in 1:20) {
    n <- sample(2:120, 1)
    add_case(paste0("uniform_big_", rep), stats::as.dist(symmetric(runif(n * (n - 1) / 2), n)))
    k <- sample(2:6, 1)
    add_case(paste0("ties_big_", rep), stats::as.dist(symmetric(sample(seq_len(k), n * (n - 1) / 2, TRUE), n)))
    lin <- random_lineages(sample(2:150, 1), depth = sample(3:10, 1), branching = sample(2:4, 1))
    metric <- sample(c("path", "reciprocal", "wu_palmer"), 1)
    d <- distance_matrix(taxo_from_lineages(lin), progress = FALSE, metric = metric)
    add_case(paste0("lineages_big_", rep), d, lineages = lin, metric = metric)
  }
}

jsonlite::write_json(
  list(generator = "R stats::hclust via make_hclust_fixture.R",
       r_version = R.version.string, cases = cases),
  out_file, auto_unbox = TRUE, null = "null", pretty = FALSE, digits = NA
)
