"""Tests for the matrix.py base — standardization, imputation, basic shape."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from valuation_matrix.matrix import Matrix


@pytest.fixture
def small_matrix() -> Matrix:
    df = pd.DataFrame(
        {
            "growth": [0.10, 0.20, 0.30, 0.40, 0.50],
            "margin": [0.20, 0.40, 0.30, 0.50, 0.10],
            "size": [1.0, 2.0, 3.0, 4.0, 5.0],
        },
        index=["A", "B", "C", "D", "E"],
    )
    target = pd.Series([5, 10, 15, 20, 25], index=df.index, name="ev_rev")
    return Matrix.from_features(df, target)


def test_shape(small_matrix: Matrix) -> None:
    assert small_matrix.n == 5
    assert small_matrix.p == 3


def test_standardized_columns_have_zero_mean_and_unit_var(small_matrix: Matrix) -> None:
    Z, _, _ = small_matrix.standardized()
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(Z.std(axis=0, ddof=0), 1, atol=1e-9)


def test_target_aligned_with_df(small_matrix: Matrix) -> None:
    assert (small_matrix.target.index == small_matrix.df.index).all()


def test_imputation_fills_nans() -> None:
    df = pd.DataFrame(
        {"growth": [0.10, np.nan, 0.30], "margin": [0.20, 0.40, np.nan]},
        index=["A", "B", "C"],
    )
    target = pd.Series([5, 10, 15], index=df.index, name="ev_rev")
    m = Matrix.from_features(df, target, impute=True)
    assert not m.df.isna().any().any()
    assert m.imputed_mask.loc["B", "growth"]
    assert m.imputed_mask.loc["C", "margin"]


def test_shifted_nonneg_is_nonneg(small_matrix: Matrix) -> None:
    M_plus = small_matrix.shifted_nonneg()
    assert (M_plus >= 0).all()
