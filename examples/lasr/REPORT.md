# LASR — Valuation Matrix Report

_Generated 2026-05-07 05:16 UTC_

## Bottom line

- **Actual EV/Revenue (NTM): 11.93x**
- **Three implied estimates from peer fundamentals:**
  - PCR (top-2 PC regression): **6.72x**
  - Peer distance (k=3 nearest in PC space): **4.63x**
  - Valuation axis (PLS-1): **5.99x**
- **Implied range: 4.63x – 6.72x  (midpoint 5.78x)**

**Trades at a ~106% premium to peer-implied fair value.**

## Universe & inputs

- **Basket:** LASR, PLTR, KTOS, AVAV, RKLB, MRCY, AXON
- **Target:** LASR
- **Multiple:** EV/Revenue (NTM)
- **Features (n=10):** ntm_revenue_growth, rev_cagr_3yr, gross_margin, ebitda_margin, fcf_margin, roic, rd_pct_revenue, capex_pct_revenue, defense_revenue_pct, log_market_cap
- **As-of:** 2026-05-07T05:05:13.094916
- **NTM revenue (consensus, n_analysts=9):** $325.2M
- **Enterprise value:** $3.88B

## 3D Factor Map

![Factor map](plots/factor_map.png)

Interactive: [`plots/factor_map.html`](plots/factor_map.html)

## PCA — what the matrix shows

- **Explained variance per PC:** PC1=45.3%, PC2=42.5%, PC3=7.7%, PC4=3.4%, PC5=0.8%
- **Cumulative through PC3:** 95.6%
- **Stable rank:** 3.70
- **Entropy rank:** 2.97

**Top-loaded features per axis:**

| Axis | Top features (loading) |
|---|---|
| PC1 | roic (+0.45), ebitda_margin (+0.43), gross_margin (+0.41), fcf_margin (+0.41) |
| PC2 | rev_cagr_3yr (+0.44), ntm_revenue_growth (+0.44), rd_pct_revenue (+0.42), capex_pct_revenue (+0.36) |
| PC3 | defense_revenue_pct (+0.82), log_market_cap (+0.30), capex_pct_revenue (+0.25), ntm_revenue_growth (+0.24) |

## PCR — peer regression on top-2 PCs

- **k = 2**
- **In-sample R²: 0.643**
- **Leave-one-out Q² (predictive R²): -3.533** — negative Q² is expected at n=7; LOO removes 1/7 of the data and the fit shifts dramatically. Treat in-sample R² as illustrative.
- **Equation:** `EV/Rev ≈ 14.17 + +0.30·PC1 + +4.88·PC2`

**Per-company fit:**

| ticker   |   actual |   pcr_predicted |   residual |
|:---------|---------:|----------------:|-----------:|
| LASR     |    11.93 |            6.72 |       5.21 |
| PLTR     |    28.56 |           20.14 |       8.43 |
| KTOS     |     4.89 |            8.96 |      -4.07 |
| AVAV     |     4.06 |            8.28 |      -4.23 |
| RKLB     |    37.97 |           32.5  |       5.47 |
| MRCY     |     5.09 |            1.18 |       3.92 |
| AXON     |     6.7  |           21.42 |     -14.73 |

![PCR residuals](plots/pcr_residuals.png)

## Peer distance — k=3 nearest neighbors in top-3 PC space

**Nearest peers (and their distances):**

| Ticker | Nearest peers |
|---|---|
| LASR | AVAV (1.43), KTOS (1.59), MRCY (1.90) |
| PLTR | AXON (4.14), KTOS (5.26), AVAV (5.64) |
| KTOS | AVAV (0.39), LASR (1.59), MRCY (1.60) |
| AVAV | KTOS (0.39), LASR (1.43), MRCY (1.48) |
| RKLB | AXON (5.28), AVAV (5.46), KTOS (5.50) |
| MRCY | AVAV (1.48), KTOS (1.60), LASR (1.90) |
| AXON | KTOS (3.64), AVAV (3.93), LASR (3.96) |

![Distance heatmap](plots/distance_heatmap.png)

## Valuation axis — supervised PLS-1 component

- **In-sample R²: 0.724**
- **Top-loaded features (the direction in feature space most correlated with the multiple):**
  - `ntm_revenue_growth` (loading +0.505)
  - `rd_pct_revenue` (loading +0.428)
  - `log_market_cap` (loading +0.409)
  - `rev_cagr_3yr` (loading +0.381)

## All three implied multiples — side by side

| ticker   |   actual |   pcr |   distance |   valuation_axis |
|:---------|---------:|------:|-----------:|-----------------:|
| LASR     |    11.93 |  6.72 |       4.63 |             5.99 |
| PLTR     |    28.56 | 20.14 |       5.36 |            21.68 |
| KTOS     |     4.89 |  8.96 |       5.53 |             8.43 |
| AVAV     |     4.06 |  8.28 |       6.18 |             7.8  |
| RKLB     |    37.97 | 32.5  |       5.23 |            34.34 |
| MRCY     |     5.09 |  1.18 |       6.61 |             1.29 |
| AXON     |     6.7  | 21.42 |       6.89 |            19.67 |

![Implied multiples](plots/implied_multiples.png)

## NMF — archetype decomposition

**k=2 archetypes:** each company is a mix of two latent types.

|      |   archetype_1 |   archetype_2 |
|:-----|--------------:|--------------:|
| LASR |          0.76 |          0.24 |
| PLTR |          0.72 |          0.28 |
| KTOS |          0.74 |          0.26 |
| AVAV |          0.72 |          0.28 |
| RKLB |          0.01 |          0.99 |
| MRCY |          1    |          0    |
| AXON |          0.47 |          0.53 |

**k=3 archetypes (more interpretable):**

- `archetype_1` → **scale-and-narrative** (top features: gross_margin + log_market_cap + ntm_revenue_growth)
- `archetype_2` → **growth-investment** (top features: rev_cagr_3yr + rd_pct_revenue + capex_pct_revenue)
- `archetype_3` → **defense-quality** (top features: defense_revenue_pct + ebitda_margin + fcf_margin)

|      |   archetype_1 |   archetype_2 |   archetype_3 |
|:-----|--------------:|--------------:|--------------:|
| LASR |          0    |          0.25 |          0.75 |
| PLTR |          0.66 |          0    |          0.34 |
| KTOS |          0.13 |          0.22 |          0.65 |
| AVAV |          0.05 |          0.26 |          0.68 |
| RKLB |          0    |          1    |          0    |
| MRCY |          0.01 |          0    |          0.99 |
| AXON |          0.67 |          0.33 |          0    |

**LASR's archetype mix:** 75% defense-quality, 25% growth-investment

## Cosine similarity & centrality

|      |   LASR |   PLTR |   KTOS |   AVAV |   RKLB |   MRCY |   AXON |
|:-----|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| LASR |   1    |  -0.72 |   0.31 |   0.44 |  -0.22 |   0.71 |  -0.42 |
| PLTR |  -0.72 |   1    |  -0.38 |  -0.55 |  -0.35 |  -0.35 |   0.45 |
| KTOS |   0.31 |  -0.38 |   1    |   0.76 |  -0.41 |   0.64 |  -0.59 |
| AVAV |   0.44 |  -0.55 |   0.76 |   1    |  -0.3  |   0.68 |  -0.68 |
| RKLB |  -0.22 |  -0.35 |  -0.41 |  -0.3  |   1    |  -0.63 |   0.07 |
| MRCY |   0.71 |  -0.35 |   0.64 |   0.68 |  -0.63 |   1    |  -0.73 |
| AXON |  -0.42 |   0.45 |  -0.59 |  -0.68 |   0.07 |  -0.73 |   1    |

**Eigenvector centrality** (higher = more representative of the basket):

|      |   centrality |
|:-----|-------------:|
| MRCY |        0.171 |
| AVAV |        0.162 |
| KTOS |        0.149 |
| AXON |        0.147 |
| LASR |        0.138 |
| PLTR |        0.133 |
| RKLB |        0.1   |

_LASR sits below median centrality — peer inferences about it carry more uncertainty._

![Similarity heatmap](plots/similarity_heatmap.png)

## Per-company leverage on PCs

How much each company drives each axis (squared score share). Companies with high leverage are partly *defining* the axis, not just being measured by it.

|      |   PC1 |   PC2 |   PC3 |
|:-----|------:|------:|------:|
| LASR | 0.055 | 0.071 | 0.136 |
| PLTR | 0.63  | 0.03  | 0.114 |
| KTOS | 0.005 | 0.037 | 0.024 |
| AVAV | 0.018 | 0.045 | 0.033 |
| RKLB | 0.233 | 0.517 | 0.075 |
| MRCY | 0.01  | 0.233 | 0.034 |
| AXON | 0.05  | 0.067 | 0.583 |

## Reconstruction error

How much of the original matrix is captured by the top-k PCs:

| k | Frobenius error | as fraction |
|---|---|---|
| 1 | 6.19 | 0.739 |
| 2 | 2.92 | 0.348 |
| 3 | 1.76 | 0.211 |
| 4 | 0.84 | 0.101 |

## Limitations

- **n = 7.** This is a small basket. All conclusions are illustrative, not statistically definitive. Adding 2-3 anchor names (LMT, NOC) is the cleanest way to add variance.
- **Single-snapshot.** Today only. v2: add 6 quarterly snapshots and a Procrustes stability check.
- **Feature selection is judgment-driven.** Different feature lists could give different multiples.
- **PCA axes are post-hoc.** Names like 'quality axis' come from inspecting loadings.
- **No causal claims.** This is comparative valuation, not a model of *why* multiples should be what they are.
