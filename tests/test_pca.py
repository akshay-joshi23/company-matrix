"""Tests for pca.py — SVD output shape, explained variance sum, effective rank bounds."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from valuation_matrix.matrix import Matrix
from valuation_matrix.pca import (
    entropy_rank,
    reconstruction_error,
    run_pca,
    stable_rank,
)


@pytest.fixture
def matrix7x10() -> Matrix:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        rng.normal(size=(7, 10)),
        index=[f"T{i}" for i in range(7)],
        columns=[f"f{i}" for i in range(10)],
    )
    target = pd.Series(rng.uniform(3, 30, size=7), index=df.index, name="y")
    return Matrix.from_features(df, target)


def test_pca_output_shapes(matrix7x10: Matrix) -> None:
    p = run_pca(matrix7x10)
    # Centered n×p has rank ≤ min(n-1, p) = min(6, 10) = 6
    assert p.n_components == 6
    assert p.scores.shape == (7, 6)
    assert p.loadings.shape == (10, 6)
    assert p.singular_values.shape == (6,)


def test_explained_variance_ratios_sum_to_one(matrix7x10: Matrix) -> None:
    p = run_pca(matrix7x10)
    # All retained components should explain 100% of the centered matrix.
    assert p.explained_variance_ratio.sum() == pytest.approx(1.0, abs=1e-9)


def test_stable_rank_lower_bound(matrix7x10: Matrix) -> None:
    p = run_pca(matrix7x10)
    sr = stable_rank(p.singular_values)
    # Stable rank is between 1 and the number of nonzero singular values.
    assert 1.0 <= sr <= p.n_components + 1e-9


def test_entropy_rank_lower_bound(matrix7x10: Matrix) -> None:
    p = run_pca(matrix7x10)
    er = entropy_rank(p.singular_values)
    assert 1.0 <= er <= p.n_components + 1e-9


def test_reconstruction_error_decreases_with_k(matrix7x10: Matrix) -> None:
    errs = [reconstruction_error(matrix7x10, k)[0] for k in [1, 2, 3, 4]]
    # Adding more PCs cannot increase reconstruction error.
    for prev, curr in zip(errs, errs[1:]):
        assert curr <= prev + 1e-9


def test_auto_k_clamps(matrix7x10: Matrix) -> None:
    p = run_pca(matrix7x10)
    k = p.auto_k(target_evr=0.999, k_max=3)
    assert k == 3  # clamped
    k = p.auto_k(target_evr=0.0, k_min=2)
    assert k == 2  # clamped to min
