"""NMF — non-negative matrix factorization for archetype decomposition.

Decompose M_+ ≈ W H. Each company's row in W is its archetype mix.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF

from .matrix import Matrix


@dataclass
class NMFResult:
    k: int
    W: pd.DataFrame  # n × k — company archetype weights (normalized to sum to 1 per row)
    H: pd.DataFrame  # k × p — archetype profiles in feature space
    reconstruction_err: float
    seed_attempts: int  # how many random_state seeds we tried before picking best


def run_nmf(
    matrix: Matrix,
    k: int = 2,
    n_seeds: int = 8,
    max_iter: int = 1000,
) -> NMFResult:
    """Fit NMF with multiple random seeds and keep the best by reconstruction error.

    Stability matters at small n — different seeds yield meaningfully different solutions.
    """
    # Min-max scale to [0, 1] per feature so all columns contribute on the same scale.
    # Plain shifted_nonneg() lets large-scale features (e.g. NTM growth in %) dominate.
    raw = matrix.df.to_numpy(dtype=float)
    col_min = raw.min(axis=0, keepdims=True)
    col_max = raw.max(axis=0, keepdims=True)
    span = np.where(col_max - col_min > 0, col_max - col_min, 1.0)
    M_plus = (raw - col_min) / span + 1e-6
    best: tuple[NMF, np.ndarray] | None = None
    best_err = np.inf

    for seed in range(n_seeds):
        try:
            model = NMF(
                n_components=k,
                init="nndsvda",
                max_iter=max_iter,
                tol=1e-6,
                random_state=seed,
            )
            W = model.fit_transform(M_plus)
        except Exception:
            continue
        if model.reconstruction_err_ < best_err:
            best_err = float(model.reconstruction_err_)
            best = (model, W)

    if best is None:
        raise RuntimeError("NMF failed for all seeds")

    model, W = best
    # Row-normalize W so it reads as an archetype mix.
    row_sums = W.sum(axis=1, keepdims=True)
    W_norm = np.divide(W, row_sums, where=row_sums > 0, out=np.zeros_like(W))

    archetype_labels = [f"archetype_{i + 1}" for i in range(k)]

    return NMFResult(
        k=k,
        W=pd.DataFrame(W_norm, index=matrix.tickers, columns=archetype_labels),
        H=pd.DataFrame(
            model.components_,
            index=archetype_labels,
            columns=matrix.feature_names,
        ),
        reconstruction_err=best_err,
        seed_attempts=n_seeds,
    )


def label_archetypes(nmf_result: NMFResult, top_k_features: int = 3) -> dict[str, str]:
    """Generate human-readable labels for each archetype based on top-loaded features."""
    labels: dict[str, str] = {}
    for archetype in nmf_result.H.index:
        top = nmf_result.H.loc[archetype].nlargest(top_k_features)
        labels[archetype] = " + ".join(top.index)
    return labels
