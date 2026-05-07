"""The data matrix M: companies × features.

This module is the foundation for everything else. It holds the raw matrix,
exposes a standardized version for unsupervised methods, and a non-negative
shifted version for NMF.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass
class Matrix:
    """The companies × features matrix and helpers.

    Holds:
      - df: raw DataFrame (rows = companies, cols = features), no target column
      - target: pd.Series indexed by ticker (e.g. EV/Revenue NTM)
      - feature_names, tickers (convenience)
      - imputed_mask: which cells were filled in (median imputation)
    """

    df: pd.DataFrame
    target: pd.Series
    imputed_mask: pd.DataFrame = field(default=None)

    def __post_init__(self) -> None:
        # Guard: tickers must be aligned across df and target.
        assert (self.df.index == self.target.index).all(), \
            "df and target must share an index"
        if self.imputed_mask is None:
            self.imputed_mask = pd.DataFrame(
                False, index=self.df.index, columns=self.df.columns
            )

    @property
    def tickers(self) -> list[str]:
        return list(self.df.index)

    @property
    def feature_names(self) -> list[str]:
        return list(self.df.columns)

    @property
    def n(self) -> int:
        return self.df.shape[0]

    @property
    def p(self) -> int:
        return self.df.shape[1]

    def standardized(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (Z, mu, sigma) — z-scored matrix and the per-column stats."""
        X = self.df.to_numpy(dtype=float)
        mu = X.mean(axis=0)
        sigma = X.std(axis=0, ddof=0)
        # Guard against zero-variance columns.
        sigma_safe = np.where(sigma > 0, sigma, 1.0)
        Z = (X - mu) / sigma_safe
        return Z, mu, sigma_safe

    def shifted_nonneg(self, eps: float = 1e-6) -> np.ndarray:
        """For NMF: shift each column to be ≥ 0."""
        X = self.df.to_numpy(dtype=float)
        shifted = X - X.min(axis=0, keepdims=True) + eps
        return shifted

    @classmethod
    def from_features(
        cls,
        features: pd.DataFrame,
        target: pd.Series,
        impute: bool = True,
    ) -> "Matrix":
        """Build from a wide DataFrame; impute column medians for missing values."""
        df = features.copy()
        target = target.copy()

        # Align indices defensively.
        common = df.index.intersection(target.index)
        df = df.loc[common]
        target = target.loc[common]

        imputed_mask = df.isna()
        if impute:
            df = df.fillna(df.median(numeric_only=True))

        return cls(df=df, target=target, imputed_mask=imputed_mask)

    def summary(self) -> str:
        lines = [
            f"Matrix: n={self.n} companies, p={self.p} features",
            f"Tickers: {', '.join(self.tickers)}",
            f"Features: {', '.join(self.feature_names)}",
            f"Imputed cells: {int(self.imputed_mask.values.sum())}/{self.n * self.p}",
        ]
        return "\n".join(lines)
