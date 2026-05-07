"""Tests for peers.py — distance matrix structure, peer-multiple weighted mean."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from valuation_matrix.matrix import Matrix
from valuation_matrix.pca import run_pca
from valuation_matrix.peers import (
    euclidean_in_pc_space,
    find_nearest_peers,
    inverse_distance_weighted_multiple,
    run_peer_distance,
)


@pytest.fixture
def pca_result():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        rng.normal(size=(7, 10)),
        index=[f"T{i}" for i in range(7)],
        columns=[f"f{i}" for i in range(10)],
    )
    target = pd.Series(rng.uniform(3, 30, size=7), index=df.index, name="y")
    matrix = Matrix.from_features(df, target)
    return run_pca(matrix), target


def test_distance_matrix_symmetric(pca_result) -> None:
    p, _ = pca_result
    D = euclidean_in_pc_space(p, k=3)
    assert (D.values == D.values.T).all()


def test_distance_matrix_zero_diagonal(pca_result) -> None:
    p, _ = pca_result
    D = euclidean_in_pc_space(p, k=3)
    assert (D.values.diagonal() == 0).all()


def test_distance_matrix_nonneg(pca_result) -> None:
    p, _ = pca_result
    D = euclidean_in_pc_space(p, k=3)
    assert (D.values >= 0).all()


def test_find_nearest_peers_excludes_self(pca_result) -> None:
    p, _ = pca_result
    D = euclidean_in_pc_space(p, k=3)
    nearest = find_nearest_peers(D, k=3)
    for ticker, peers in nearest.items():
        peer_names = [name for name, _ in peers]
        assert ticker not in peer_names


def test_inverse_distance_weighting_collapses_to_mean_at_equal_dist() -> None:
    nearest = {"A": [("B", 1.0), ("C", 1.0)]}
    multiples = pd.Series({"B": 10.0, "C": 20.0})
    out = inverse_distance_weighted_multiple(nearest, multiples)
    assert out["A"] == pytest.approx(15.0)


def test_run_peer_distance_full(pca_result) -> None:
    p, target = pca_result
    result = run_peer_distance(p, target, k=3)
    assert result.distance_matrix.shape == (7, 7)
    assert len(result.nearest_peers) == 7
    assert len(result.implied_multiple) == 7
    assert (result.implied_multiple > 0).all()
