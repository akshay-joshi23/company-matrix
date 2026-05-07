"""Procrustes alignment for cross-period factor stability."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes


def loading_alignment(loadings_a: pd.DataFrame, loadings_b: pd.DataFrame) -> dict:
    """Align two PCA loading matrices and return per-axis cosine similarity.

    Both matrices must share the same feature index.
    """
    A = loadings_a.to_numpy()
    B = loadings_b.to_numpy()
    if A.shape != B.shape:
        # Truncate to common width.
        k = min(A.shape[1], B.shape[1])
        A = A[:, :k]
        B = B[:, :k]

    R, scale = orthogonal_procrustes(A, B)
    B_aligned = B @ R.T  # rotate B back into A's frame

    per_axis_cos = []
    for j in range(A.shape[1]):
        a = A[:, j]
        b = B_aligned[:, j]
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        cos = float(np.dot(a, b) / denom) if denom > 0 else 0.0
        per_axis_cos.append(cos)

    return {
        "rotation": R,
        "scale": float(scale),
        "per_axis_cosine": per_axis_cos,
        "mean_cosine": float(np.mean(per_axis_cos)),
    }
