"""Validate the packaged taxobase structure and release invariants."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Ensure this checker imports the repository source rather than an older
# taxodist release installed in site-packages.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from taxodist import __version__, load_taxobase


def validate_matrix(matrix, labels, name):
    expected_shape = (len(labels), len(labels))
    if matrix.shape != expected_shape:
        raise ValueError(f"{name} has shape {matrix.shape}, expected {expected_shape}.")
    if list(matrix.index) != list(labels) or list(matrix.columns) != list(labels):
        raise ValueError(f"{name} labels do not match the reference taxon order.")
    values = matrix.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains missing or infinite distances.")
    if not np.allclose(values, values.T):
        raise ValueError(f"{name} is not symmetric.")
    if not np.allclose(np.diag(values), 0):
        raise ValueError(f"{name} does not have a zero diagonal.")


def main():
    taxobase = load_taxobase()
    metadata = taxobase.get("metadata")

    if not metadata or metadata.get("package_version") == "legacy":
        raise ValueError(
            "The repository still contains the legacy taxobase.json without "
            "release metadata. Export it again from the R package, explicitly "
            "writing to taxodist/data/taxobase.json in this Python repository."
        )

    if metadata.get("package_version") != __version__:
        raise ValueError(
            f"taxobase was exported for version {metadata.get('package_version')}, "
            f"not {__version__}; run tools/export_taxobase.R before release."
        )
    if metadata.get("distance_definition") != (
        "0 for identical nodes; otherwise 1 / depth(MRCA)"
    ):
        raise ValueError("Unexpected taxobase distance definition.")

    validate_matrix(
        taxobase["matrix"], taxobase["found_taxa"], "reference matrix"
    )
    validate_matrix(
        taxobase["statistical_matrix"],
        taxobase["statistical_taxa"],
        "statistical matrix",
    )

    pairwise = taxobase["pairwise"]
    expected = 0.0 if pairwise["taxon_a"] == pairwise["taxon_b"] else (
        1.0 / pairwise["mrca_depth"]
    )
    if not np.isclose(pairwise["distance"], expected):
        raise ValueError("The packaged pairwise example uses a stale distance rule.")

    closest = taxobase["closest"]["distance"].dropna().to_numpy(dtype=float)
    if len(closest) > 1 and np.any(np.diff(closest) < 0):
        raise ValueError("The packaged closest-relative result is not sorted.")

    print(
        "taxobase OK — "
        f"{len(taxobase['found_taxa'])} reference taxa, "
        f"{len(taxobase['statistical_taxa'])} statistical taxa, "
        f"generated {metadata.get('generated_on')}"
    )


if __name__ == "__main__":
    main()