"""PCA / SVD on the standardized matrix.

We use sklearn's PCA with the 'full' SVD solver — recommended for tiny n.
We also expose raw singular values (for effective-rank computation) and the
loadings matrix (V) for interpretation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA as SklearnPCA

from .matrix import Matrix


@dataclass
class PCAResult:
    """Output of PCA on the standardized matrix."""

    scores: pd.DataFrame  # (n × k_max), index=tickers, cols=PC1..PCk
    loadings: pd.DataFrame  # (p × k_max), index=feature names, cols=PC1..PCk
    explained_variance: np.ndarray  # (k_max,) — eigenvalues of cov
    explained_variance_ratio: np.ndarray  # (k_max,) — share of total variance
    singular_values: np.ndarray  # (k_max,) — raw σᵢ from SVD
    n_components: int  # number of components actually computed (≤ n-1)

    @property
    def cumulative_evr(self) -> np.ndarray:
        return np.cumsum(self.explained_variance_ratio)

    def auto_k(self, target_evr: float = 0.80, k_min: int = 2, k_max: int = 3) -> int:
        """Smallest k whose cumulative EVR ≥ target, clamped to [k_min, k_max]."""
        cum = self.cumulative_evr
        k = int(np.searchsorted(cum, target_evr) + 1)
        return max(k_min, min(k_max, k))


def run_pca(matrix: Matrix) -> PCAResult:
    """Run PCA on the standardized matrix.

    After mean-centering an n×p matrix, the rank is at most min(n-1, p).
    For n=7, p=10, that's 6 — never more than 6 useful PCs.
    """
    Z, _, _ = matrix.standardized()
    n, p = Z.shape
    n_components = min(n - 1, p)

    pca = SklearnPCA(n_components=n_components, svd_solver="full")
    scores = pca.fit_transform(Z)

    pc_labels = [f"PC{i + 1}" for i in range(n_components)]

    return PCAResult(
        scores=pd.DataFrame(scores, index=matrix.tickers, columns=pc_labels),
        loadings=pd.DataFrame(
            pca.components_.T, index=matrix.feature_names, columns=pc_labels
        ),
        explained_variance=pca.explained_variance_,
        explained_variance_ratio=pca.explained_variance_ratio_,
        singular_values=pca.singular_values_,
        n_components=n_components,
    )


def stable_rank(singular_values: np.ndarray) -> float:
    """Stable rank: (Σσᵢ)² / Σσᵢ² — a continuous measure of effective dimensionality."""
    s = np.asarray(singular_values, dtype=float)
    s = s[s > 1e-12]
    return float(s.sum() ** 2 / (s ** 2).sum())


def entropy_rank(singular_values: np.ndarray) -> float:
    """Entropy-based effective rank: exp(-Σ pᵢ log pᵢ) where p = σ²/Σσ²."""
    s = np.asarray(singular_values, dtype=float)
    s = s[s > s.max() * 1e-10] if s.max() > 0 else s
    if len(s) == 0:
        return 0.0
    p = s ** 2 / (s ** 2).sum()
    entropy = -float((p * np.log(p)).sum())
    return float(np.exp(entropy))


def reconstruction_error(
    matrix: Matrix, k: int
) -> tuple[float, float]:
    """Frobenius reconstruction error using top-k PCs.

    Returns (absolute_error, error_ratio). error_ratio = err / ||M_std||_F.
    """
    Z, _, _ = matrix.standardized()
    pca = SklearnPCA(n_components=k, svd_solver="full")
    scores = pca.fit_transform(Z)
    Z_hat = scores @ pca.components_  # back to feature space
    err = float(np.linalg.norm(Z - Z_hat, "fro"))
    total = float(np.linalg.norm(Z, "fro"))
    return err, err / total if total > 0 else 0.0
