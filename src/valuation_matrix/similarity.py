"""Cosine similarity matrix and eigenvector centrality."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.metrics.pairwise import cosine_similarity

from .matrix import Matrix


@dataclass
class SimilarityResult:
    similarity_matrix: pd.DataFrame  # n × n cosine similarities (signed)
    centrality: pd.Series  # eigenvector centrality, normalized to sum to 1


def run_similarity(matrix: Matrix) -> SimilarityResult:
    Z, _, _ = matrix.standardized()
    S = cosine_similarity(Z)
    S_df = pd.DataFrame(S, index=matrix.tickers, columns=matrix.tickers)

    # Eigenvector centrality: take leading eigvec of |S| with diagonal zeroed
    S_abs = np.abs(S).copy()
    np.fill_diagonal(S_abs, 0.0)
    eigvals, eigvecs = eigh(S_abs)
    leading = eigvecs[:, -1]
    leading = np.abs(leading)
    if leading.sum() > 0:
        leading = leading / leading.sum()

    centrality = pd.Series(leading, index=matrix.tickers, name="centrality")
    return SimilarityResult(similarity_matrix=S_df, centrality=centrality)
