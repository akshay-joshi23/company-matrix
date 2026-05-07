"""Per-company leverage on each PC.

For each company, leverage_i_pc_j ≈ contribution of company i to PC j's variance.
High leverage means the company is partly *defining* the axis, not just being measured by it.
"""
from __future__ import annotations

import pandas as pd

from .pca import PCAResult


def per_company_leverage(pca_result: PCAResult) -> pd.DataFrame:
    """For each (company, PC), compute (score² / total_PC_variance)."""
    scores = pca_result.scores.to_numpy()
    # Variance per PC = mean of squared scores (since centered)
    pc_var = (scores ** 2).sum(axis=0)
    pc_var_safe = pc_var.copy()
    pc_var_safe[pc_var_safe == 0] = 1.0
    leverage = (scores ** 2) / pc_var_safe[None, :]
    return pd.DataFrame(
        leverage,
        index=pca_result.scores.index,
        columns=pca_result.scores.columns,
    )
