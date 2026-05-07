"""Principal Component Regression: regress y on top-k PC scores."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut

from .pca import PCAResult


@dataclass
class PCRResult:
    k: int
    coefficients: pd.Series  # indexed by PC label
    intercept: float
    r2_in_sample: float
    r2_loo: float  # leave-one-out — the only honest R² at small n
    fitted: pd.Series  # predicted y per ticker
    residuals: pd.Series  # y - y_hat per ticker
    target_name: str


def run_pcr(
    pca_result: PCAResult,
    y: pd.Series,
    k: int | None = None,
    target_evr: float = 0.80,
    k_max: int = 3,
) -> PCRResult:
    """Fit PCR on the top-k PCs.

    If k is None, choose smallest k with cumulative EVR ≥ target_evr, capped at k_max.
    """
    if k is None:
        k = pca_result.auto_k(target_evr=target_evr, k_max=k_max)

    X = pca_result.scores.iloc[:, :k].to_numpy()
    y_arr = y.to_numpy(dtype=float)

    model = LinearRegression()
    model.fit(X, y_arr)
    y_hat = model.predict(X)

    # Q² (predictive R²) via leave-one-out: aggregate residuals across folds,
    # then compute R² on the aggregated predictions.
    loo_pred = np.empty_like(y_arr)
    for train_idx, test_idx in LeaveOneOut().split(X):
        fold_model = LinearRegression().fit(X[train_idx], y_arr[train_idx])
        loo_pred[test_idx] = fold_model.predict(X[test_idx])
    ss_res = float(((y_arr - loo_pred) ** 2).sum())
    ss_tot = float(((y_arr - y_arr.mean()) ** 2).sum())
    r2_loo = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")

    r2_in = float(model.score(X, y_arr))

    pc_labels = list(pca_result.scores.columns[:k])
    return PCRResult(
        k=k,
        coefficients=pd.Series(model.coef_, index=pc_labels),
        intercept=float(model.intercept_),
        r2_in_sample=r2_in,
        r2_loo=r2_loo,
        fitted=pd.Series(y_hat, index=y.index),
        residuals=pd.Series(y_arr - y_hat, index=y.index),
        target_name=str(y.name) if y.name else "target",
    )
