# valuation-matrix

A small, technically interesting Python project that values a target equity using **matrix functions** on a peer set — not DCF, not historical multiples, not LLM debate. PCA, NMF, principal-component regression, peer-distance, and a supervised valuation axis, applied to a basket of premium-multiple defense-tech equities to value **nLight (LASR)**.

> *"Matrices are the basis of a lot of things for quantitative modeling. Let's actually use them as engines, not just as data containers."*

---

## TL;DR

For nLight (LASR) versus six premium-multiple defense-tech peers (PLTR, KTOS, AVAV, RKLB, MRCY, AXON), the pipeline produces three independent estimates of the fair EV/Revenue (NTM) multiple from peer fundamentals, plus a factor decomposition, a similarity matrix, an archetype mix, and a stable-rank diagnostic of the basket.

See [`examples/lasr/REPORT.md`](examples/lasr/REPORT.md) for the full report.

![3D factor map](examples/lasr/plots/factor_map.png)

*The interactive version is [`examples/lasr/plots/factor_map.html`](examples/lasr/plots/factor_map.html) — drag to rotate.*

---

## What the matrix is

It's a 7×10 spreadsheet — companies on the rows, fundamentals on the columns:

| | NTM growth | 3y CAGR | gross margin | EBITDA margin | FCF margin | ROIC | R&D % | capex % | defense % | log mcap |
|---|---|---|---|---|---|---|---|---|---|---|
| LASR | 14.5% | 2.6% | 30% | -3% | … | … | 18% | … | 67% | 9.60 |
| PLTR | 44% | 33% | 82% | 32% | … | … | 12% | … | 54% | 11.51 |
| … | | | | | | | | | | |

Plus a separate target column: **EV/Revenue (NTM)** — what we're trying to explain.

Everything else in this repo is a **function of that matrix**.

---

## The seven matrix functions

Each function takes the matrix as input and produces *numbers* (or a smaller, interpretable matrix). The 3D plot is a hook; the numbers are the analysis.

| Function | What it computes | What it answers |
|---|---|---|
| **PCA** (SVD) | Top-3 principal components: scores, loadings, explained variance | "What are the natural axes of difference in this basket?" |
| **PCR** (regression on PC scores) | A line through PC space that predicts EV/Revenue | "Given the basket's structure, what should the multiple be?" |
| **Peer distance** (Euclidean on top-3 PCs) | k=3 nearest neighbors per company; distance-weighted peer multiple | "Who is the target *actually* most similar to?" |
| **Valuation axis** (PLS-1) | The single feature direction most correlated with the multiple | "What's the cleanest one-dimensional valuation factor?" |
| **NMF** | Each company decomposed into k=2 or k=3 archetypes | "What kinds of companies exist in this basket?" |
| **Cosine similarity + eigenvector centrality** | Pairwise similarity matrix + centrality score per company | "Who's central, who's an outlier?" |
| **Stable rank + reconstruction error** | Effective dimensionality + how much info top-k PCs capture | "Is a 3D plot honest, or are we hiding dimensions?" |

For nLight specifically, we get **three independent fair-multiple estimates** that triangulate to a defensible range, plus a basket-level diagnostic that says how much faith to put in any of them.

---

## How the math works (intuition, not formulas)

**PCA.** You have 7 companies in 10-dimensional feature space. PCA finds the 2 or 3 *best angles* to view this cloud from — the angles that show the most spread between companies. Each axis becomes a *blend* of original features. For our basket, the math discovered:

- **PC1 (45% of variance) → Quality axis** (gross margin, EBITDA margin, FCF margin, ROIC all loading positively)
- **PC2 (43%) → Growth-investment axis** (NTM growth, 3y CAGR, R&D %, capex % all loading positively)
- **PC3 (8%) → Defense-mix axis** (defense_revenue_pct loading +0.82, dominant)

**PCR.** Once PCA gives us 2-3 stable axes, we draw a line through PC space that predicts the multiple. With 7 data points and 10 features, naive regression overfits horribly — but regressing on *just 2 PCs* is well-conditioned. Plug LASR's PC coordinates into the line; get its predicted multiple.

**Peer distance.** Forget the math for a moment. In top-3 PC space, find LASR's 3 nearest neighbors. Take the inverse-distance-weighted mean of their multiples. This is the closest analog to how analysts actually pick comps.

**Valuation axis (PLS-1).** A *supervised* version of PCA: rather than finding the direction of greatest feature variance, find the direction whose projection most correlates with the multiple. Output: a third independent estimate of LASR's fair multiple.

**NMF.** Each company is decomposed as a non-negative mixture of $k$ archetypes — discovered, not pre-specified. For our basket the math finds three: a *scale-and-narrative* archetype (mostly PLTR, AXON), a *growth-investment* archetype (RKLB, partly KTOS/AVAV), and a *defense-quality* archetype (MRCY, LASR, KTOS, AVAV). LASR is ~75% defense-quality archetype.

**Effective rank.** With singular values $\sigma_1, \ldots, \sigma_r$, the *stable rank* $\frac{(\sum \sigma_i)^2}{\sum \sigma_i^2}$ tells you the basket's effective dimensionality. Ours is **3.7** — meaning the 7 companies live in a roughly 4-dimensional structure, and our 3D plot captures 96% of it.

---

## Project structure

```
valuation-matrix/
├── README.md                  # this file
├── pyproject.toml
├── data/
│   ├── tickers.yaml           # the basket
│   ├── manual_disclosures.yaml  # researched defense-revenue %
│   └── cache/                 # cached fundamentals (auto-generated)
├── src/valuation_matrix/
│   ├── data.py                # yfinance pipeline
│   ├── matrix.py              # M-matrix object + standardization
│   ├── pca.py                 # SVD-based PCA, stable rank, reconstruction error
│   ├── pcr.py                 # principal-component regression with LOO Q²
│   ├── peers.py               # Euclidean peer distance in PC space
│   ├── nmf.py                 # archetype decomposition (min-max preprocessed)
│   ├── valuation_axis.py      # PLS-1 supervised axis
│   ├── similarity.py          # cosine similarity + eigenvector centrality
│   ├── leverage.py            # per-company variance contribution
│   ├── procrustes.py          # cross-period factor stability (v2)
│   ├── plot.py                # Plotly 3D factor map + heatmaps + bar charts
│   ├── report.py              # generate per-ticker REPORT.md
│   └── cli.py                 # `valuation-matrix --target LASR`
├── notebooks/
│   └── 01_walkthrough.ipynb   # narrated pass through every step
├── examples/
│   └── lasr/                  # the actual nLight valuation
│       ├── REPORT.md
│       └── plots/
└── tests/                     # pytest suite for the math modules
```

---

## Quickstart

```bash
git clone <this repo>
cd valuation-matrix
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .

# Pull data, run the pipeline, regenerate the LASR report:
valuation-matrix --target LASR

# Or in Python:
from valuation_matrix.report import generate_report
generate_report("LASR")
```

Edit `data/tickers.yaml` to change the basket; edit `data/manual_disclosures.yaml` to update the defense-revenue percentages; pass `--no-cache` to force a fresh data pull.

---

## What this is not

- Not a DCF model.
- Not a backtest. No alpha, no Sharpe, no LLM debate.
- Not a financial-advice product. With n=7, every conclusion is illustrative — see the [Limitations](#limitations) section in the report.

---

## Why the math matters here

Three reasons matrices are the right tool:

1. **Comp valuation is intrinsically a multi-company, multi-feature problem.** The "matrix" framing is more honest than picking 3 comps and waving hands.
2. **At small n, unsupervised structure-finding (PCA, NMF, similarity) is statistically more robust than regression alone.** We use regression carefully, on 2 PCs not 10 features.
3. **The methods cross-check each other.** Three implied multiples that triangulate is much stronger evidence than one regression coefficient.

---

## Limitations

- **n = 7.** Cap and gown wisdom: small-n analysis is illustrative, not statistical. The repo's `examples/lasr/REPORT.md` says so explicitly.
- **Single-snapshot.** Today only. v2 adds 6 quarterly snapshots and a Procrustes stability check on the PCs.
- **Feature selection is judgment-driven.** Different feature lists could produce different multiples.
- **PCA axes are post-hoc.** Their names ("quality axis," "growth-investment axis") come from inspecting loadings — they are not pre-specified.

---

## v2 ideas

- Add 2-3 boring-defense anchor names (LMT, NOC, LDOS) to widen variance and discover new structure.
- Build the panel: 6 quarters × 7 companies = 42 observations, with Procrustes stability across time.
- Streamlit UI: pick any ticker + peer set interactively.
- Sector presets: premium SaaS, biotech, frontier energy, etc.
- Tensor decomposition (Tucker) on the panel for dynamic factor structure.
