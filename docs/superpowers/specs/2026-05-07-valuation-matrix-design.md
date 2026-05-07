# valuation-matrix — Design Spec

**Date:** 2026-05-07
**Author:** Akshay Joshi
**Status:** Locked for v1 build

## Goal

Build a small, technically interesting open-source Python project that estimates the fair valuation multiple of a target company by chaining three matrix-based methods on a peer set. First concrete deliverable: a defensible EV/Revenue valuation of nLight (LASR) versus 6 premium-multiple defense-tech peers.

The project is simultaneously:
1. A real valuation tool (output: an nLight valuation report).
2. A learning vehicle for matrix-based quantitative methods (PCA, principal component regression, peer distance).
3. A public repo demonstrating the pipeline on a real basket.

## Non-goals

- Not a backtest of trading signals. No P&L claims, no Sharpe ratios, no LLM-driven decisions.
- Not a DCF model. Multiple-based comparative valuation only.
- Not a dataset infrastructure project. Use free APIs and cache locally; no warehouse.
- No web app or hosted service for v1. Notebook + CLI + static HTML plot are sufficient.

## Universe

7 tickers total: 1 target + 6 premium-multiple defense / new-defense peers.

| Ticker | Company | Role |
|---|---|---|
| LASR | nLight | target |
| PLTR | Palantir | peer |
| KTOS | Kratos | peer |
| AVAV | AeroVironment | peer |
| RKLB | Rocket Lab | peer |
| MRCY | Mercury Systems | peer |
| AXON | Axon | peer |

Future: option to add boring-defense anchors (LMT, NOC, LDOS) for variance and to broaden the basket. v2.

## Time scope

Most recent 6 quarterly snapshots per company. Provides ~42 panel observations (7 × 6) without committing to formal panel econometrics.

## Anchor multiple

Primary: **EV/Revenue (NTM)**. Works across the basket regardless of profitability.
Secondary cross-check: **EV/Gross Profit (TTM)**.

## Feature set (matrix columns)

The matrix M is n × p where n = 7 (companies) and p ≈ 8–10 (features). Standardize all columns to z-scores before any matrix method.

Locked feature list for v1:

| # | Feature | Source | Group |
|---|---|---|---|
| 1 | NTM revenue growth (%) | Analyst estimates / FMP | Growth |
| 2 | 3-yr trailing revenue CAGR (%) | Computed from filings | Growth |
| 3 | Gross margin (TTM, %) | Income statement | Margin |
| 4 | EBITDA margin (TTM, %) | Income statement | Margin |
| 5 | FCF margin (TTM, %) | Cash flow statement | Margin |
| 6 | ROIC (TTM, %) | Computed | Quality |
| 7 | R&D as % of revenue (TTM) | Income statement | Quality |
| 8 | % gov / defense revenue (latest disclosed) | 10-K segment data | Mix |
| 9 | Backlog growth (YoY, %) | 10-K / 10-Q (where disclosed) | Growth |
| 10 | Log market cap | Price × shares | Scale |

If a feature is missing for a company (e.g., backlog not disclosed), it gets the basket median imputation, with a flag column for tracking which were imputed. Missing-feature handling is tracked in the cached data.

The target column (kept separate from M):
- y = EV/Revenue (NTM)

## Method chain (the three steps)

### Step 1 — PCA on standardized M
Compute SVD: `M_std = U Σ Vᵀ`. Keep top 3 principal components.

Outputs:
- 3D coordinates per company (the PCA scores)
- Loadings matrix V (which feature contributes how much to each PC)
- Explained variance ratio per PC

Interpretation step: inspect loadings to label each PC with a human-readable name (predicted: PC1 = growth, PC2 = quality/margin, PC3 = business-model / hardware-vs-software).

### Step 2 — Principal Component Regression (PCR)
Regress y (EV/Revenue) on the top-k PC scores from Step 1.
- k = 2 by default; allow k = 3 as an option
- Use ordinary OLS at this dimensionality (no need for ridge — PCs are orthogonal by construction, and k ≤ 3 is well within n = 7's degrees of freedom).
- Report fitted line equation, R², and per-company residuals (y_actual − y_predicted)

Output for LASR:
- Predicted EV/Revenue from peer fundamentals
- Residual = premium / discount versus prediction

### Step 3 — Distance-based peer multiple (sanity check)
Compute the pairwise distance matrix D between all companies. Important math note: with n = 7 and p ≈ 10, the full empirical covariance is rank-deficient, so a vanilla Mahalanobis distance is undefined. Two options that both work at this scale:

- **Default (v1):** Distances computed in **PCA score space** using the top 3 PCs from Step 1. Dimensions are orthogonal by construction, distance is well-defined and consistent with the factor map.
- **Alternative (cross-check):** Diagonal Mahalanobis (i.e., Euclidean on standardized features) — sidesteps the rank issue by ignoring off-diagonal covariance.

For each company, identify k = 3 nearest peers and compute a peer multiple as the inverse-distance-weighted mean of the peers' EV/Revenue.

Output for LASR:
- Top 3 nearest peers (often more useful than the regression on its own)
- Distance-weighted implied multiple
- Comparison to PCR-implied multiple — agreement strengthens confidence; divergence flags a story to investigate

## Additional matrix functions (added 2026-05-07)

Beyond the three-step chain, the project computes the following additional quantities directly from M. Each produces *numbers*, not pictures, that go in the report.

### A. Effective rank and reconstruction error
- **Stable rank** of M: `(Σσᵢ)² / Σσᵢ²` — a single number describing the basket's effective dimensionality. If close to 2 or 3, the 3D plot captures essentially everything.
- **Rank-k reconstruction error**: how much info is lost using only top-k PCs. Quantifies whether keeping PC3 is worth it.

### B. NMF — non-negative matrix factorization
Decompose `M_+ ≈ W·H` with k = 2 archetypes (k = 3 reported as a sensitivity).

Output: each company's archetype weight vector (rows of W). Renders as plain English: "LASR ≈ 0.62 × growth-tech + 0.31 × hardware-defense + 0.07 × software-services."

This requires shifting M to non-negative space first (subtract column min, not z-score). NMF runs on this shifted matrix as a separate transform from the standardized M used for PCA — they live side-by-side.

### C. Cosine similarity matrix
A 7×7 matrix S where `Sᵢⱼ = cos(angle between company i and company j in standardized feature space)`. Renders as a heatmap; also seeds the eigenvector centrality computation.

### D. Eigenvector centrality on similarity matrix
The top eigenvector of S gives each company a centrality score. Companies with low centrality are "unusual" in the basket and signal that a peer-multiple inference about them is less reliable. Reported per company.

### E. Generalized eigenvalue — the "valuation axis"
Solve the generalized eigenvalue problem to find the single direction in feature space whose projection most strongly correlates with EV/Revenue. This is *supervised* (uses y), in contrast to PCA which is unsupervised.

For a clean implementation we use a partial-least-squares-style first component (X-y covariance maximizer):
- Compute `c = Xᵀy` (after centering both)
- Normalize c to unit length — this is the valuation axis loading vector
- Project companies onto c → their valuation axis score
- Regress y on the score → get an implied multiple per company

This is a third independent estimate of LASR's fair multiple (after PCR and distance-based).

### F. Procrustes alignment across quarters
For each pair of consecutive quarters, run PCA separately, then align their loading matrices via Procrustes rotation. Output: a similarity score per axis indicating whether PC1, PC2, PC3 are stable across time or are quarterly noise.

### G. Per-company variance contribution (leverage)
For each company, compute its leverage — its contribution to each PC. Output: a leverage score per company per PC. Companies with high leverage on a PC are *defining* that axis, not just being measured by it.

### Output bundle (numbers per company in the report)

For LASR specifically, the report includes:

| Quantity | Source method |
|---|---|
| PC1, PC2, PC3 scores | PCA |
| NMF archetype mix (k=2 and k=3) | NMF |
| PCR-implied EV/Revenue | PCR (top-2 PCs) |
| Distance-implied EV/Revenue (k=3 nearest peers) | Mahalanobis on PC scores |
| Valuation-axis-implied EV/Revenue | Generalized eigenvalue / PLS-1 |
| Top 3 nearest peers + their multiples | Distance |
| Cosine similarity to every other company | Similarity matrix |
| Eigenvector centrality score | Centrality |
| Per-PC leverage scores | Variance contribution |

Plus basket-level numbers:
- Stable rank of M
- Per-PC explained variance
- Per-PC stability (Procrustes) across the 6 quarters
- Top-PC reconstruction error

## Visualizations

1. **3D PCA factor map** (Plotly `scatter_3d`)
   - X = PC1, Y = PC2, Z = PC3
   - Color = EV/Revenue (red-blue diverging colormap)
   - Size = log market cap
   - Text on hover = ticker + key features
   - Saved as standalone interactive HTML in the repo

2. **Distance heatmap** (Plotly `imshow`)
   - 7 × 7 matrix of Mahalanobis distances
   - Quick visual of who clusters with whom

3. **Residual bar chart** (Plotly bar)
   - Per-company premium / discount versus PCR fit
   - LASR highlighted

## Repository structure

```
valuation-matrix/
├── README.md                      # The math explained simply, embeds the 3D plot
├── pyproject.toml                 # uv-managed
├── data/
│   ├── tickers.yaml               # The basket; edit to change scope
│   └── cache/                     # Cached quarterly fundamentals
├── src/valuation_matrix/
│   ├── __init__.py
│   ├── data.py                    # Pull from yfinance + FMP, build the matrix
│   ├── matrix.py                  # Standardize, the M-matrix object
│   ├── pca.py                     # SVD-based PCA, loadings, scores
│   ├── pcr.py                     # Principal component regression
│   ├── peers.py                   # Mahalanobis distance, k-NN peer multiple
│   ├── plot.py                    # Plotly: 3D map, heatmap, residual bars
│   └── report.py                  # Generate per-ticker REPORT.md
├── notebooks/
│   ├── 01_walkthrough.ipynb       # Pedagogical pass through every step
│   └── 02_nlight.ipynb            # Real nLight valuation
├── examples/
│   └── nlight/REPORT.md           # The 1-page deliverable
└── tests/
    ├── test_matrix.py             # Standardization, missing-feature handling
    ├── test_pca.py                # SVD output shape, explained variance sums
    └── test_peers.py              # Mahalanobis math
```

## Tech stack

| Concern | Choice | Why |
|---|---|---|
| Language | Python 3.12 | Standard for this work |
| Package manager | uv | Fast, modern, reproducible |
| Numerics | numpy, pandas, scikit-learn | sklearn has PCA + Ridge + k-NN |
| Plotting | Plotly | Interactive 3D scatter is the headline visualization |
| Notebooks | Jupyter | Lowest friction; Marimo as future option |
| Data sources | yfinance (price / market cap), FMP free tier (fundamentals) | Free, sufficient for 7 tickers × 6 quarters |
| Output formats | Markdown REPORT.md per ticker, standalone HTML for plots | Easy to share / screenshot |

## Output: the nLight valuation report

A 1-page Markdown deliverable produced by `report.py`, containing:

1. Basket and feature summary table.
2. The 3D PCA factor map (embedded as a screenshot, with link to interactive HTML).
3. PCR fit equation and R².
4. PCR-implied EV/Revenue for nLight, plus implied EV → implied price per share.
5. Top 3 distance-based peers and the distance-weighted implied multiple.
6. Residual / premium-discount bar chart with nLight highlighted.
7. A short narrative paragraph synthesizing the two implied multiples into a defensible range.
8. Limitations section: explicit honesty about n = 7, single-snapshot bias, feature selection sensitivity.

## Limitations (acknowledged in the README)

- **Small n (= 7).** All conclusions are illustrative, not statistical. The repo will say so plainly.
- **Feature selection is judgment-driven.** Different feature lists could produce different multiples. The 10 features above are defensible defaults but not "correct."
- **PCA axes are post-hoc interpretations.** The labels "growth axis," "quality axis," "business-model axis" are educated guesses; actual loadings may differ.
- **Multiple as static target.** A company's EV/Revenue is a noisy point-in-time measurement — using NTM partly addresses this but doesn't eliminate it.
- **No causal claims.** This is descriptive comp valuation, not a model of *why* multiples should be what they are.

## Build sequence (rough)

1. Scaffold repo, pyproject.toml, package layout.
2. `data.py`: pull all features for all 7 tickers, cache locally.
3. `matrix.py`: build M, standardize, document missing-data policy.
4. `pca.py`: SVD, loadings, scores, explained-variance.
5. `pcr.py`: regression on top-k PCs, residuals.
6. `peers.py`: Mahalanobis distance, k-NN peer multiple.
7. `plot.py`: the 3D factor map first (the headline plot).
8. `report.py`: tie it together, generate REPORT.md.
9. Two notebooks: walkthrough and nlight.
10. Tests for matrix, pca, peers.
11. README with math explained simply, embedding the 3D plot screenshot.

## Future / v2

- Boring-defense anchors (LMT, NOC, LDOS) added to the basket for variance.
- Tensor decomposition over time (companies × features × quarters).
- Streamlit UI: pick a ticker + peer set interactively.
- Sector presets (premium SaaS, biotech, etc.).
- Walk-forward stability test: how stable are the PCs across quarters?
