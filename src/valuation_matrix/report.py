"""Generate a per-ticker REPORT.md with all matrix outputs and embedded plots."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .data import build_features_dataframe
from .leverage import per_company_leverage
from .matrix import Matrix
from .nmf import label_archetypes, run_nmf
from .pca import entropy_rank, reconstruction_error, run_pca, stable_rank
from .pcr import run_pcr
from .peers import run_peer_distance
from .plot import (
    distance_heatmap,
    factor_map_3d,
    implied_multiples_chart,
    residual_bars,
    save_figure,
    similarity_heatmap,
)
from .similarity import run_similarity
from .valuation_axis import run_valuation_axis


@dataclass
class FullPipeline:
    """The complete output bundle of the matrix pipeline for a basket."""

    matrix: Matrix
    target: pd.Series
    diagnostics: pd.DataFrame
    pca: object
    pcr: object
    peer: object
    nmf2: object
    nmf3: object
    valuation_axis: object
    similarity: object
    leverage: pd.DataFrame
    target_ticker: str

    @property
    def implied_multiples(self) -> pd.DataFrame:
        return pd.DataFrame({
            "actual": self.target,
            "pcr": self.pcr.fitted,
            "distance": self.peer.implied_multiple,
            "valuation_axis": self.valuation_axis.fitted,
        }).reindex(self.target.index)


def run_pipeline(target_ticker: str = "LASR", use_cache: bool = True) -> FullPipeline:
    """Run the full chain and return all outputs."""
    features, target, diagnostics = build_features_dataframe(use_cache=use_cache)
    matrix = Matrix.from_features(features, target)

    pca = run_pca(matrix)
    pcr = run_pcr(pca, target, k=2)
    peer = run_peer_distance(pca, target, k=3)
    nmf2 = run_nmf(matrix, k=2)
    nmf3 = run_nmf(matrix, k=3)
    va = run_valuation_axis(matrix)
    sim = run_similarity(matrix)
    lev = per_company_leverage(pca)

    return FullPipeline(
        matrix=matrix,
        target=target,
        diagnostics=diagnostics,
        pca=pca,
        pcr=pcr,
        peer=peer,
        nmf2=nmf2,
        nmf3=nmf3,
        valuation_axis=va,
        similarity=sim,
        leverage=lev,
        target_ticker=target_ticker,
    )


def _consensus_implied(pipe: FullPipeline) -> dict:
    t = pipe.target_ticker
    pcr_v = float(pipe.pcr.fitted[t])
    dist_v = float(pipe.peer.implied_multiple[t])
    va_v = float(pipe.valuation_axis.fitted[t])
    arr = np.array([pcr_v, dist_v, va_v])
    return {
        "pcr": pcr_v,
        "distance": dist_v,
        "valuation_axis": va_v,
        "low": float(arr.min()),
        "high": float(arr.max()),
        "mid": float(arr.mean()),
        "actual": float(pipe.target[t]),
    }


def _format_pct(x: float | None, digits: int = 1) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    return f"{x * 100:.{digits}f}%"


def _name_archetypes(labels: dict[str, str]) -> dict[str, str]:
    """Give each archetype a short readable name based on its dominant features."""
    names: dict[str, str] = {}
    for arch, label in labels.items():
        feats = [f.strip() for f in label.split(" + ")]
        if any("growth" in f or "cagr" in f for f in feats) and any(
            "rd_" in f or "capex_" in f for f in feats
        ):
            name = "growth-investment"
        elif any("growth" in f or "cagr" in f for f in feats) and any(
            "log_market" in f or "gross_margin" in f for f in feats
        ):
            name = "scale-and-narrative"
        elif any("defense" in f for f in feats) and any(
            "fcf_margin" in f or "ebitda_margin" in f or "roic" in f for f in feats
        ):
            name = "defense-quality"
        elif any("ebitda_margin" in f or "fcf_margin" in f or "roic" in f for f in feats):
            name = "profitability"
        else:
            # Fallback: use top 2 features.
            name = "+".join(feats[:2])
        names[arch] = name
    return names


def render_markdown(pipe: FullPipeline, plots_dir: Path) -> str:
    t = pipe.target_ticker
    target_diag = pipe.diagnostics.loc[t]
    consensus = _consensus_implied(pipe)
    arch_labels = label_archetypes(pipe.nmf3, top_k_features=3)

    lines: list[str] = []
    push = lines.append

    push(f"# {t} — Valuation Matrix Report")
    push("")
    push(f"_Generated {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}_")
    push("")

    push("## Bottom line")
    push("")
    push(f"- **Actual EV/Revenue (NTM): {consensus['actual']:.2f}x**")
    push(f"- **Three implied estimates from peer fundamentals:**")
    push(f"  - PCR (top-2 PC regression): **{consensus['pcr']:.2f}x**")
    push(f"  - Peer distance (k=3 nearest in PC space): **{consensus['distance']:.2f}x**")
    push(f"  - Valuation axis (PLS-1): **{consensus['valuation_axis']:.2f}x**")
    push(f"- **Implied range: {consensus['low']:.2f}x – {consensus['high']:.2f}x  (midpoint {consensus['mid']:.2f}x)**")
    actual = consensus['actual']
    mid = consensus['mid']
    if actual > mid * 1.10:
        verdict = f"**Trades at a ~{((actual / mid - 1) * 100):.0f}% premium to peer-implied fair value.**"
    elif actual < mid * 0.90:
        verdict = f"**Trades at a ~{((1 - actual / mid) * 100):.0f}% discount to peer-implied fair value.**"
    else:
        verdict = f"**Roughly fair vs peer-implied value (actual within ±10% of midpoint).**"
    push("")
    push(verdict)
    push("")

    push("## Universe & inputs")
    push("")
    push(f"- **Basket:** {', '.join(pipe.matrix.tickers)}")
    push(f"- **Target:** {t}")
    push(f"- **Multiple:** EV/Revenue (NTM)")
    push(f"- **Features (n={pipe.matrix.p}):** {', '.join(pipe.matrix.feature_names)}")
    push(f"- **As-of:** {target_diag['as_of']}")
    push(f"- **NTM revenue (consensus, n_analysts={int(target_diag['n_analysts']) if pd.notna(target_diag['n_analysts']) else 'n/a'}):** ${target_diag['ntm_revenue'] / 1e6:,.1f}M")
    push(f"- **Enterprise value:** ${target_diag['enterprise_value'] / 1e9:,.2f}B")
    push("")

    push("## 3D Factor Map")
    push("")
    push(f"![Factor map]({plots_dir.name}/factor_map.png)")
    push("")
    push(f"Interactive: [`{plots_dir.name}/factor_map.html`]({plots_dir.name}/factor_map.html)")
    push("")

    push("## PCA — what the matrix shows")
    push("")
    evr = pipe.pca.explained_variance_ratio
    push(f"- **Explained variance per PC:** " + ", ".join(f"PC{i+1}={v:.1%}" for i, v in enumerate(evr[:5])))
    push(f"- **Cumulative through PC3:** {pipe.pca.cumulative_evr[2]:.1%}")
    push(f"- **Stable rank:** {stable_rank(pipe.pca.singular_values):.2f}")
    push(f"- **Entropy rank:** {entropy_rank(pipe.pca.singular_values):.2f}")
    push("")

    push("**Top-loaded features per axis:**")
    push("")
    push("| Axis | Top features (loading) |")
    push("|---|---|")
    for pc in ["PC1", "PC2", "PC3"]:
        if pc in pipe.pca.loadings.columns:
            loadings = pipe.pca.loadings[pc]
            top = loadings.abs().nlargest(4)
            entries = [
                f"{feat} ({loadings[feat]:+.2f})"
                for feat in top.index
            ]
            push(f"| {pc} | {', '.join(entries)} |")
    push("")

    push("## PCR — peer regression on top-2 PCs")
    push("")
    push(f"- **k = {pipe.pcr.k}**")
    push(f"- **In-sample R²: {pipe.pcr.r2_in_sample:.3f}**")
    q2 = pipe.pcr.r2_loo
    if q2 < 0:
        q2_note = " — negative Q² is expected at n=7; LOO removes 1/7 of the data and the fit shifts dramatically. Treat in-sample R² as illustrative."
    else:
        q2_note = ""
    push(f"- **Leave-one-out Q² (predictive R²): {q2:.3f}**{q2_note}")
    push(f"- **Equation:** `EV/Rev ≈ {pipe.pcr.intercept:.2f} + " + " + ".join(
        f"{c:+.2f}·{pc}" for pc, c in pipe.pcr.coefficients.items()
    ) + "`")
    push("")

    push("**Per-company fit:**")
    push("")
    df = pd.DataFrame({
        "actual": pipe.target,
        "pcr_predicted": pipe.pcr.fitted,
        "residual": pipe.pcr.residuals,
    }).round(2)
    push(df.to_markdown())
    push("")
    push(f"![PCR residuals]({plots_dir.name}/pcr_residuals.png)")
    push("")

    push("## Peer distance — k=3 nearest neighbors in top-3 PC space")
    push("")
    push("**Nearest peers (and their distances):**")
    push("")
    push("| Ticker | Nearest peers |")
    push("|---|---|")
    for tk in pipe.matrix.tickers:
        peer_str = ", ".join(f"{p} ({d:.2f})" for p, d in pipe.peer.nearest_peers[tk])
        push(f"| {tk} | {peer_str} |")
    push("")
    push(f"![Distance heatmap]({plots_dir.name}/distance_heatmap.png)")
    push("")

    push("## Valuation axis — supervised PLS-1 component")
    push("")
    va = pipe.valuation_axis
    push(f"- **In-sample R²: {va.r2_in_sample:.3f}**")
    top_load = va.loading.abs().nlargest(4)
    push("- **Top-loaded features (the direction in feature space most correlated with the multiple):**")
    for feat in top_load.index:
        push(f"  - `{feat}` (loading {va.loading[feat]:+.3f})")
    push("")

    push("## All three implied multiples — side by side")
    push("")
    impl = pipe.implied_multiples.round(2)
    push(impl.to_markdown())
    push("")
    push(f"![Implied multiples]({plots_dir.name}/implied_multiples.png)")
    push("")

    push("## NMF — archetype decomposition")
    push("")
    push("**k=2 archetypes:** each company is a mix of two latent types.")
    push("")
    push(pipe.nmf2.W.round(2).to_markdown())
    push("")
    push("**k=3 archetypes (more interpretable):**")
    push("")
    short_arch_names = _name_archetypes(arch_labels)
    for arch in pipe.nmf3.W.columns:
        push(f"- `{arch}` → **{short_arch_names[arch]}** (top features: {arch_labels[arch]})")
    push("")
    push(pipe.nmf3.W.round(2).to_markdown())
    push("")
    push(f"**{t}'s archetype mix:** " + ", ".join(
        f"{int(round(w * 100))}% {short_arch_names[a]}"
        for a, w in pipe.nmf3.W.loc[t].sort_values(ascending=False).items()
        if w > 0.05
    ))
    push("")

    push("## Cosine similarity & centrality")
    push("")
    push(pipe.similarity.similarity_matrix.round(2).to_markdown())
    push("")
    push("**Eigenvector centrality** (higher = more representative of the basket):")
    push("")
    push(pipe.similarity.centrality.sort_values(ascending=False).round(3).to_markdown())
    push("")
    centrality_t = pipe.similarity.centrality[t]
    if centrality_t < pipe.similarity.centrality.median():
        push(f"_{t} sits below median centrality — peer inferences about it carry more uncertainty._")
    else:
        push(f"_{t} sits at or above median centrality — peer inferences are more reliable._")
    push("")
    push(f"![Similarity heatmap]({plots_dir.name}/similarity_heatmap.png)")
    push("")

    push("## Per-company leverage on PCs")
    push("")
    push("How much each company drives each axis (squared score share). Companies with high leverage are partly *defining* the axis, not just being measured by it.")
    push("")
    push(pipe.leverage.iloc[:, :3].round(3).to_markdown())
    push("")

    push("## Reconstruction error")
    push("")
    push("How much of the original matrix is captured by the top-k PCs:")
    push("")
    push("| k | Frobenius error | as fraction |")
    push("|---|---|---|")
    for k_val in [1, 2, 3, 4]:
        err, ratio = reconstruction_error(pipe.matrix, k_val)
        push(f"| {k_val} | {err:.2f} | {ratio:.3f} |")
    push("")

    push("## Limitations")
    push("")
    push("- **n = 7.** This is a small basket. All conclusions are illustrative, not statistically definitive. Adding 2-3 anchor names (LMT, NOC) is the cleanest way to add variance.")
    push("- **Single-snapshot.** Today only. v2: add 6 quarterly snapshots and a Procrustes stability check.")
    push("- **Feature selection is judgment-driven.** Different feature lists could give different multiples.")
    push("- **PCA axes are post-hoc.** Names like 'quality axis' come from inspecting loadings.")
    push("- **No causal claims.** This is comparative valuation, not a model of *why* multiples should be what they are.")
    push("")

    return "\n".join(lines)


def generate_report(
    target_ticker: str = "LASR",
    output_dir: str | Path | None = None,
    use_cache: bool = True,
) -> Path:
    """Run pipeline, save all plots, write REPORT.md. Returns the report path."""
    pipe = run_pipeline(target_ticker=target_ticker, use_cache=use_cache)

    if output_dir is None:
        output_dir = Path(__file__).resolve().parents[2] / "examples" / target_ticker.lower()
    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    market_cap = pipe.diagnostics["market_cap"].astype(float)

    fig_factor = factor_map_3d(pipe.pca, pipe.target, market_cap)
    save_figure(
        fig_factor,
        html_path=plots_dir / "factor_map.html",
        png_path=plots_dir / "factor_map.png",
    )

    fig_dist = distance_heatmap(pipe.peer)
    save_figure(
        fig_dist,
        html_path=plots_dir / "distance_heatmap.html",
        png_path=plots_dir / "distance_heatmap.png",
    )

    fig_sim = similarity_heatmap(pipe.similarity.similarity_matrix)
    save_figure(
        fig_sim,
        html_path=plots_dir / "similarity_heatmap.html",
        png_path=plots_dir / "similarity_heatmap.png",
    )

    fig_resid = residual_bars(pipe.pcr, pipe.target, highlight=target_ticker)
    save_figure(
        fig_resid,
        html_path=plots_dir / "pcr_residuals.html",
        png_path=plots_dir / "pcr_residuals.png",
    )

    fig_impl = implied_multiples_chart(
        pipe.target,
        pipe.pcr.fitted,
        pipe.peer.implied_multiple,
        pipe.valuation_axis.fitted,
        highlight=target_ticker,
    )
    save_figure(
        fig_impl,
        html_path=plots_dir / "implied_multiples.html",
        png_path=plots_dir / "implied_multiples.png",
    )

    md = render_markdown(pipe, plots_dir)
    report_path = output_dir / "REPORT.md"
    report_path.write_text(md)
    return report_path
