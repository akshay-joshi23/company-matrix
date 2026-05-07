"""Plotly visualizations: 3D factor map, distance heatmap, residual bars.

Per subagent 5 research:
  - log-scale color for the heavily skewed multiple
  - markers+text mode for always-visible ticker labels
  - aspectmode='cube' so PC3 (smaller variance) doesn't get squashed
  - HTML output via fig.write_html(..., include_plotlyjs='cdn') for slim files
  - PNG via fig.write_image(..., width=1200, height=900, scale=2) for retina
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .matrix import Matrix
from .pca import PCAResult
from .pcr import PCRResult
from .peers import PeerResult


def _pc_label(loadings: pd.DataFrame, pc: str, n: int = 2) -> str:
    """Build a short axis label by naming the top-loaded features on this PC."""
    top = loadings[pc].abs().nlargest(n).index
    return f"{pc} — {', '.join(top)}"


def factor_map_3d(
    pca_result: PCAResult,
    target: pd.Series,
    market_cap: pd.Series,
    title: str = "Defense premium-multiple basket — 3D factor map",
) -> go.Figure:
    """Headline 3D scatter: PC1×PC2×PC3, color=multiple, size=log market cap, labels=tickers."""
    scores = pca_result.scores
    tickers = list(scores.index)
    pc1 = scores["PC1"].to_numpy()
    pc2 = scores["PC2"].to_numpy()
    pc3 = scores["PC3"].to_numpy() if "PC3" in scores.columns else np.zeros_like(pc1)

    multiples = target.reindex(tickers).to_numpy(dtype=float)
    log_mcap = np.log10(market_cap.reindex(tickers).to_numpy(dtype=float))
    # Marker size 14..44 px from log market cap.
    if log_mcap.max() > log_mcap.min():
        size_norm = 14 + 30 * (log_mcap - log_mcap.min()) / (log_mcap.max() - log_mcap.min())
    else:
        size_norm = np.full_like(log_mcap, 24)

    log_mult = np.log10(np.maximum(multiples, 0.01))

    hover_lines = [
        f"<b>{tk}</b><br>"
        f"EV/Revenue NTM: {m:.2f}x<br>"
        f"Mkt cap: ${mc / 1e9:.2f}B<br>"
        f"PC1: {p1:.2f} | PC2: {p2:.2f} | PC3: {p3:.2f}"
        for tk, m, mc, p1, p2, p3 in zip(
            tickers, multiples, market_cap.reindex(tickers).to_numpy(),
            pc1, pc2, pc3,
        )
    ]

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=pc1, y=pc2, z=pc3,
                mode="markers+text",
                text=tickers,
                textposition="top center",
                textfont=dict(size=13, color="black", family="Arial Black"),
                marker=dict(
                    size=size_norm,
                    color=log_mult,
                    colorscale="Viridis",
                    colorbar=dict(
                        title=dict(text="EV/Rev NTM", side="right"),
                        tickvals=np.log10([3, 5, 10, 20, 40]),
                        ticktext=["3x", "5x", "10x", "20x", "40x"],
                    ),
                    opacity=0.92,
                    line=dict(width=1, color="white"),
                ),
                customdata=hover_lines,
                hovertemplate="%{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title=_pc_label(pca_result.loadings, "PC1")),
            yaxis=dict(title=_pc_label(pca_result.loadings, "PC2")),
            zaxis=dict(title=_pc_label(pca_result.loadings, "PC3")),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.1)),
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, t=60, b=0),
        width=1100,
        height=800,
    )
    return fig


def distance_heatmap(peer_result: PeerResult, title: str = "Pairwise distance (top-3 PC space)") -> go.Figure:
    D = peer_result.distance_matrix
    fig = go.Figure(
        data=go.Heatmap(
            z=D.to_numpy(),
            x=D.columns,
            y=D.index,
            colorscale="Magma_r",
            colorbar=dict(title="Distance"),
            text=D.round(2).to_numpy(),
            texttemplate="%{text}",
            textfont=dict(size=11),
        )
    )
    fig.update_layout(
        title=title,
        width=720,
        height=620,
        yaxis=dict(autorange="reversed"),
        margin=dict(l=80, r=40, t=60, b=80),
    )
    return fig


def similarity_heatmap(similarity_matrix: pd.DataFrame, title: str = "Cosine similarity") -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=similarity_matrix.to_numpy(),
            x=similarity_matrix.columns,
            y=similarity_matrix.index,
            colorscale="RdBu",
            zmid=0,
            colorbar=dict(title="cos sim"),
            text=similarity_matrix.round(2).to_numpy(),
            texttemplate="%{text}",
            textfont=dict(size=11),
        )
    )
    fig.update_layout(
        title=title,
        width=720,
        height=620,
        yaxis=dict(autorange="reversed"),
        margin=dict(l=80, r=40, t=60, b=80),
    )
    return fig


def residual_bars(
    pcr_result: PCRResult,
    target: pd.Series,
    highlight: str | None = None,
    title: str = "PCR residuals: actual − fitted EV/Revenue",
) -> go.Figure:
    """Per-company premium/discount vs PCR fit. Highlight one ticker."""
    df = pd.DataFrame({"actual": target, "fitted": pcr_result.fitted})
    df["residual"] = df["actual"] - df["fitted"]
    df = df.sort_values("residual", ascending=True)

    colors = [
        "#d6604d" if r > 0 else "#4393c3"
        for r in df["residual"]
    ]
    if highlight:
        colors = [
            "gold" if t == highlight else c
            for t, c in zip(df.index, colors)
        ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=df.index,
                y=df["residual"],
                marker_color=colors,
                text=[f"{r:+.2f}" for r in df["residual"]],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=title,
        yaxis=dict(title="Residual (turns of EV/Rev)"),
        xaxis=dict(title=""),
        width=820,
        height=480,
        margin=dict(l=60, r=40, t=60, b=60),
    )
    return fig


def implied_multiples_chart(
    target: pd.Series,
    pcr_implied: pd.Series,
    distance_implied: pd.Series,
    valuation_axis_implied: pd.Series,
    highlight: str | None = None,
    title: str = "Implied vs actual EV/Revenue NTM",
) -> go.Figure:
    """Per-company comparison of three implied multiples plus actual."""
    df = pd.DataFrame({
        "actual": target,
        "PCR": pcr_implied,
        "Distance (k=3)": distance_implied,
        "Valuation axis": valuation_axis_implied,
    }).reindex(target.index)

    fig = go.Figure()
    for col, color in [
        ("actual", "#222"),
        ("PCR", "#1f77b4"),
        ("Distance (k=3)", "#2ca02c"),
        ("Valuation axis", "#ff7f0e"),
    ]:
        fig.add_trace(go.Bar(
            x=df.index, y=df[col], name=col,
            marker_color=color, opacity=0.9 if col == "actual" else 0.7,
        ))
    fig.update_layout(
        title=title,
        barmode="group",
        yaxis=dict(title="EV/Revenue NTM (x)"),
        xaxis=dict(title=""),
        width=920,
        height=520,
        margin=dict(l=60, r=40, t=60, b=60),
    )
    if highlight:
        fig.add_vline(
            x=highlight, line_dash="dot", line_color="gold", line_width=2,
        )
    return fig


def save_figure(fig: go.Figure, html_path: str | Path, png_path: str | Path | None = None) -> None:
    html_path = Path(html_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    if png_path is not None:
        png_path = Path(png_path)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(png_path), width=1200, height=900, scale=2)
