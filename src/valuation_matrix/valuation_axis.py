"""The 'valuation axis' — supervised first-component direction maximizing target covariance.

Implemented as PLS-1 with one component, equivalent to the closed-form
v = X^T y / ||X^T y||. Avoids the rank-deficient generalized eigenproblem.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression

from .matrix import Matrix


@dataclass
class ValuationAxisResult:
    loading: pd.Series  # p-vector — the direction in feature space
    score: pd.Series  # n-vector — projection of each company onto the axis
    fitted: pd.Series  # implied multiple per company from regression on the axis
    coefficient: float  # slope of the regression
    intercept: float
    r2_in_sample: float


def run_valuation_axis(matrix: Matrix) -> ValuationAxisResult:
    """Fit PLS-1, project, regress."""
    Z, _, _ = matrix.standardized()
    y = matrix.target.to_numpy(dtype=float)
    y_centered = y - y.mean()

    pls = PLSRegression(n_components=1, scale=False)
    pls.fit(Z, y_centered)

    # Loading vector: x_weights_ is the unit-norm direction.
    loading = pls.x_weights_.flatten()
    loading = loading / np.linalg.norm(loading)

    score = Z @ loading  # n-vector

    # Regress y on the score for an interpretable scalar coefficient.
    score_mean = score.mean()
    coef = np.cov(score, y, ddof=0)[0, 1] / np.var(score, ddof=0)
    intercept = y.mean() - coef * score_mean
    fitted = coef * score + intercept

    ss_res = np.sum((y - fitted) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return ValuationAxisResult(
        loading=pd.Series(loading, index=matrix.feature_names, name="valuation_axis_loading"),
        score=pd.Series(score, index=matrix.tickers, name="valuation_axis_score"),
        fitted=pd.Series(fitted, index=matrix.tickers, name="valuation_axis_implied_multiple"),
        coefficient=float(coef),
        intercept=float(intercept),
        r2_in_sample=float(r2),
    )
