"""Distance-based peer multiple.

Compute pairwise Mahalanobis distance in PC score space (where dimensions
are orthogonal and well-conditioned), find top-k nearest peers per company,
and produce inverse-distance-weighted peer multiples.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .pca import PCAResult


@dataclass
class PeerResult:
    distance_matrix: pd.DataFrame  # n × n
    nearest_peers: dict[str, list[tuple[str, float]]]  # ticker -> [(peer, dist), ...]
    implied_multiple: pd.Series  # ticker -> distance-weighted peer multiple
    k_neighbors: int


def euclidean_in_pc_space(
    pca_result: PCAResult,
    k: int | None = None,
    target_evr: float = 0.95,
    k_max: int = 3,
) -> pd.DataFrame:
    """Pairwise Euclidean distance restricted to the top-k PCs.

    We use Euclidean on top-k PCs (not Mahalanobis-with-eigenvalue-normalization)
    because at small n eigenvalue normalization causes distance concentration —
    every pair ends up roughly equidistant. Restricting to top-k retains real
    structure.
    """
    if k is None:
        cum = pca_result.cumulative_evr
        k = int(np.searchsorted(cum, target_evr) + 1)
        k = max(2, min(k_max, k, pca_result.n_components))
    scores_k = pca_result.scores.iloc[:, :k].to_numpy()

    n = scores_k.shape[0]
    D = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.sqrt(((scores_k[i] - scores_k[j]) ** 2).sum()))
            D[i, j] = d
            D[j, i] = d
    return pd.DataFrame(D, index=pca_result.scores.index, columns=pca_result.scores.index)


def find_nearest_peers(
    distance_matrix: pd.DataFrame, k: int
) -> dict[str, list[tuple[str, float]]]:
    """Per ticker: top-k nearest others (excluding self), with distances."""
    out: dict[str, list[tuple[str, float]]] = {}
    for ticker in distance_matrix.index:
        row = distance_matrix.loc[ticker].drop(ticker).sort_values()
        out[ticker] = list(row.head(k).items())
    return out


def inverse_distance_weighted_multiple(
    nearest_peers: dict[str, list[tuple[str, float]]],
    multiples: pd.Series,
    eps: float = 1e-9,
) -> pd.Series:
    """Compute weighted-mean peer multiple per ticker."""
    rows: dict[str, float] = {}
    for ticker, peers in nearest_peers.items():
        weights = np.array([1.0 / max(d, eps) for _, d in peers])
        peer_multiples = np.array([float(multiples.loc[p]) for p, _ in peers])
        rows[ticker] = float((weights * peer_multiples).sum() / weights.sum())
    return pd.Series(rows, name="distance_implied_multiple")


def run_peer_distance(
    pca_result: PCAResult,
    multiples: pd.Series,
    k: int = 3,
    pc_subspace_k: int | None = None,
) -> PeerResult:
    D = euclidean_in_pc_space(pca_result, k=pc_subspace_k)
    nearest = find_nearest_peers(D, k=k)
    implied = inverse_distance_weighted_multiple(nearest, multiples)
    return PeerResult(
        distance_matrix=D,
        nearest_peers=nearest,
        implied_multiple=implied,
        k_neighbors=k,
    )
