"""
The optional compiled pairwise kernel (taxodist/_pairwise.c) and its pure
NumPy fallback. Tests that need the compiled module are skipped when it was
not built; the wiring is also exercised with a Python stand-in, so the
Python lines are covered on every installation.
"""
import random
import sys

import numpy as np
import pytest

import taxodist.distance as distance
from taxodist.distance import (
    _distance_block,
    _mrca_depths_from,
    _mrca_index,
    _pairwise_block,
    _prefix_node_ids,
    _metric_values,
)

try:
    from taxodist import _pairwise as compiled
except ImportError:  # pragma: no cover - depends on the build
    compiled = None

needs_compiled = pytest.mark.skipif(
    compiled is None, reason="compiled extension not built"
)


def _lineages(n=40, seed=3):
    rng = random.Random(seed)
    out = [
        [f"n{d + 1}_{rng.randint(0, 2)}" for d in range(rng.randint(1, 9))]
        for _ in range(n)
    ]
    return out + [None, [], ["n1_0"], ["Other", "root"], out[0]]


class _PythonKernel:
    """Python stand-in with the signature of the compiled kernel."""

    def pairwise(self, adj, pos, lens, missing, code, r0, r1, c0, c1, out):
        n = len(pos)
        index = {"n": n, "adj": adj, "pos": pos, "lens": lens}
        metric = distance.METRICS[code]
        for k, row in enumerate(range(r0, r1)):
            depths = _mrca_depths_from(index, row)[c0:c1]
            out[k] = _metric_values(depths, lens[row], lens[c0:c1], metric)
        out[missing[r0:r1].astype(bool), :] = np.nan
        out[:, missing[c0:c1].astype(bool)] = np.nan


def _numpy(monkeypatch):
    monkeypatch.setattr(distance, "_extension", None)


@pytest.mark.parametrize("metric", distance.METRICS)
def test_stand_in_kernel_is_wired_like_the_numpy_path(monkeypatch, metric):
    lineages = _lineages()
    _numpy(monkeypatch)
    expected = _pairwise_block(lineages, metric)
    expected_block = _distance_block(lineages[:7], lineages[7:], metric)
    monkeypatch.setattr(distance, "_extension", _PythonKernel())
    assert distance.extension_available()
    np.testing.assert_array_equal(_pairwise_block(lineages, metric), expected)
    np.testing.assert_array_equal(
        _distance_block(lineages[:7], lineages[7:], metric), expected_block
    )


@needs_compiled
@pytest.mark.parametrize("metric", distance.METRICS)
def test_compiled_kernel_equals_numpy_path(monkeypatch, metric):
    lineages = _lineages()
    monkeypatch.setattr(distance, "_extension", compiled)
    fast = _pairwise_block(lineages, metric)
    fast_block = _distance_block(lineages[:11], lineages[11:], metric)
    degenerate = [
        _pairwise_block([], metric), _pairwise_block([None], metric),
        _pairwise_block([["a"]], metric), _pairwise_block([[], []], metric),
        _distance_block([["a"]], [], metric), _distance_block([], [], metric),
    ]
    _numpy(monkeypatch)
    slow = _pairwise_block(lineages, metric)
    np.testing.assert_array_equal(fast, slow)  # NaN-aware, bit identical
    np.testing.assert_array_equal(
        fast_block, _distance_block(lineages[:11], lineages[11:], metric)
    )
    expected = [
        _pairwise_block([], metric), _pairwise_block([None], metric),
        _pairwise_block([["a"]], metric), _pairwise_block([[], []], metric),
        _distance_block([["a"]], [], metric), _distance_block([], [], metric),
    ]
    for got, want in zip(degenerate, expected):
        assert got.shape == want.shape
        np.testing.assert_array_equal(got, want)


@needs_compiled
def test_compiled_kernel_validates_its_buffers():
    ids, lens = _prefix_node_ids([["a", "b"], ["a", "c"]])
    index = _mrca_index(ids, lens)
    missing = np.zeros(2, dtype=bool)
    out = np.empty((2, 2))
    args = (index["adj"], index["pos"], index["lens"], missing, 0)
    compiled.pairwise(*args, 0, 2, 0, 2, out)
    assert out.tolist() == [[0.0, 1.0], [1.0, 0.0]]
    with pytest.raises(ValueError, match="range"):
        compiled.pairwise(*args, 0, 3, 0, 2, out)
    with pytest.raises(ValueError, match="range"):
        compiled.pairwise(*args, 0, 2, 1, 0, out)
    with pytest.raises(ValueError, match="out has the wrong size"):
        compiled.pairwise(*args, 0, 2, 0, 1, out)
    with pytest.raises(ValueError, match="adj has the wrong size"):
        compiled.pairwise(index["adj"][:0], index["pos"], index["lens"],
                          missing, 0, 0, 2, 0, 2, out)
    with pytest.raises(ValueError, match="lens has the wrong size"):
        compiled.pairwise(index["adj"], index["pos"], index["lens"][:1],
                          missing, 0, 0, 2, 0, 2, out)
    with pytest.raises(ValueError, match="missing has the wrong size"):
        compiled.pairwise(index["adj"], index["pos"], index["lens"],
                          missing[:1], 0, 0, 2, 0, 2, out)
    with pytest.raises(ValueError, match="pos out of range"):
        compiled.pairwise(index["adj"], np.array([0, 5]), index["lens"],
                          missing, 0, 0, 2, 0, 2, out)
    with pytest.raises(ValueError, match="out has the wrong size"):
        compiled.pairwise(*args, 0, 2, 0, 2, out.astype(np.float32))
    with pytest.raises(ValueError, match="contiguous"):
        compiled.pairwise(*args, 0, 2, 0, 2, np.empty((2, 2)).T[::-1])
    with pytest.raises(TypeError):
        compiled.pairwise(*args, 0, 2, 0, 2, "not a buffer")


def test_environment_variable_disables_the_extension(monkeypatch):
    monkeypatch.setenv("TAXODIST_NO_EXTENSION", "1")
    assert distance._load_extension() is None
    monkeypatch.delenv("TAXODIST_NO_EXTENSION")
    assert distance._load_extension() is compiled


def test_missing_extension_falls_back_silently(monkeypatch):
    monkeypatch.delenv("TAXODIST_NO_EXTENSION", raising=False)
    monkeypatch.setitem(sys.modules, "taxodist._pairwise", None)
    monkeypatch.delattr(sys.modules["taxodist"], "_pairwise", raising=False)
    assert distance._load_extension() is None
    monkeypatch.setattr(distance, "_extension", None)
    assert not distance.extension_available()
    matrix = _pairwise_block([["a", "b"], ["a", "c"]], "path")
    assert matrix.tolist() == [[0.0, 2.0], [2.0, 0.0]]


@pytest.mark.parametrize("n", [1, 2, 9])
def test_prefix_ids_encode_paths_and_missing_depths(n):
    lineages = _lineages(n)
    ids, lens = _prefix_node_ids(lineages)
    assert ids.shape == (len(lineages), max(lens))
    for row, lineage in enumerate(lineages):
        size = len(lineage or ())
        assert (ids[row, :size] >= 0).all() and (ids[row, size:] == -1).all()
    for a, ia in enumerate(lineages):
        for b, ib in enumerate(lineages):
            if ia is None or ib is None:
                continue
            common = distance._common_prefix_depth(ia, ib)
            same = int(((ids[a] == ids[b]) & (ids[a] >= 0)).sum())
            assert same == common


def test_metric_values_broadcast_scalar_depths():
    values = _metric_values(2, [2, 3, 4], 2, "reciprocal")
    assert values.tolist() == [0.0, 0.5, 0.5]
    assert _metric_values(0, [2, 3], 3, "path").tolist() == [np.inf, np.inf]
