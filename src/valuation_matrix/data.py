"""Data pipeline: pull fundamentals from yfinance, build the feature matrix.

Per subagent research:
  - yfinance covers all 7 tickers without API key
  - Capex is already negative, so FCF = OCF + Capex
  - `Ticker.revenue_estimate` `+1y` row gives NTM forward growth and revenue
  - Effective tax rate computed from Pretax / Tax Provision; clamped to [0, 40%]
"""
from __future__ import annotations

import json
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
TICKERS_FILE = DATA_DIR / "tickers.yaml"
MANUAL_DISCLOSURES_FILE = DATA_DIR / "manual_disclosures.yaml"

FEATURE_COLUMNS = [
    "ntm_revenue_growth",     # %
    "rev_cagr_3yr",           # %
    "gross_margin",           # 0-1
    "ebitda_margin",          # 0-1 (can be negative)
    "fcf_margin",             # 0-1 (can be negative)
    "roic",                   # 0-1 (can be negative)
    "rd_pct_revenue",         # 0-1
    "capex_pct_revenue",      # 0-1 (always negative-of-positive-flow → flipped to magnitude)
    "defense_revenue_pct",    # 0-1
    "log_market_cap",         # log10($USD)
]


def load_basket() -> dict[str, Any]:
    return yaml.safe_load(TICKERS_FILE.read_text())


def load_manual_disclosures() -> dict[str, Any]:
    return yaml.safe_load(MANUAL_DISCLOSURES_FILE.read_text())


def _safe_row(df: pd.DataFrame, key: str) -> pd.Series:
    """Return a row by name if present, sorted most-recent-first; otherwise empty."""
    if df is None or df.empty or key not in df.index:
        return pd.Series(dtype=float)
    s = df.loc[key]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[0]
    return s.sort_index(ascending=False)


def _ttm(series: pd.Series) -> float | None:
    """Trailing 12 months from a quarterly Series (most-recent 4 quarters)."""
    s = series.dropna()
    if len(s) < 4:
        return None
    return float(s.iloc[:4].sum())


def _latest(series: pd.Series) -> float | None:
    s = series.dropna()
    return float(s.iloc[0]) if len(s) else None


def pull_ticker_features(
    ticker: str,
    defense_pct: float,
    cache: bool = True,
    cache_max_age_hours: float = 24,
) -> dict[str, Any]:
    """Pull all features for one ticker. Returns a dict with `features` and `diagnostic`."""
    cache_path = CACHE_DIR / f"{ticker}.json"
    if cache and cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text())
            ts = datetime.fromisoformat(payload["diagnostic"]["as_of"])
            age_hr = (datetime.utcnow() - ts).total_seconds() / 3600
            if age_hr < cache_max_age_hours:
                return payload
        except Exception:
            pass

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = yf.Ticker(ticker)
        info = t.info or {}
        qis = t.quarterly_income_stmt
        qcf = t.quarterly_cashflow
        qbs = t.quarterly_balance_sheet
        ais = t.income_stmt

    # Income / cash flow / balance sheet rows
    rev_q = _safe_row(qis, "Total Revenue")
    gp_q = _safe_row(qis, "Gross Profit")
    rd_q = _safe_row(qis, "Research And Development")
    eb_q = _safe_row(qis, "EBITDA")
    ebit_q = _safe_row(qis, "EBIT")
    pretax_q = _safe_row(qis, "Pretax Income")
    tax_q = _safe_row(qis, "Tax Provision")
    ocf_q = _safe_row(qcf, "Operating Cash Flow")
    capex_q = _safe_row(qcf, "Capital Expenditure")
    debt_q = _safe_row(qbs, "Total Debt")
    cash_q = _safe_row(qbs, "Cash And Cash Equivalents")
    equity_q = _safe_row(qbs, "Stockholders Equity")

    ttm_rev = _ttm(rev_q)
    ttm_gp = _ttm(gp_q)
    ttm_rd = _ttm(rd_q)
    ttm_eb = _ttm(eb_q)
    ttm_ebit = _ttm(ebit_q)
    ttm_pretax = _ttm(pretax_q)
    ttm_tax = _ttm(tax_q)
    ttm_ocf = _ttm(ocf_q)
    ttm_capex = _ttm(capex_q)  # already negative

    # Margins
    gross_margin = ttm_gp / ttm_rev if ttm_rev and ttm_gp is not None else None
    ebitda_margin = ttm_eb / ttm_rev if ttm_rev and ttm_eb is not None else None
    rd_pct = ttm_rd / ttm_rev if ttm_rev and ttm_rd is not None else None

    fcf = None
    if ttm_ocf is not None and ttm_capex is not None:
        fcf = ttm_ocf + ttm_capex  # capex already negative
    fcf_margin = fcf / ttm_rev if (fcf is not None and ttm_rev) else None
    capex_pct = abs(ttm_capex) / ttm_rev if (ttm_capex is not None and ttm_rev) else None

    # ROIC: NOPAT / invested capital. NOPAT = EBIT × (1 - eff tax).
    eff_tax = 0.21  # default US federal-only assumption
    if ttm_pretax and ttm_tax and ttm_pretax > 0:
        eff_tax = float(ttm_tax / ttm_pretax)
    eff_tax = max(0.0, min(0.40, eff_tax))
    nopat = ttm_ebit * (1 - eff_tax) if ttm_ebit is not None else None

    debt = _latest(debt_q) or 0.0
    cash = _latest(cash_q) or 0.0
    equity = _latest(equity_q) or 0.0
    invested_capital = (debt + equity) - cash
    roic = (nopat / invested_capital) if (nopat is not None and invested_capital > 0) else None

    # 3-year revenue CAGR from annual filings
    ann_rev = _safe_row(ais, "Total Revenue").dropna()
    rev_cagr_3yr = None
    if len(ann_rev) >= 4:
        latest_rev, three_yrs_ago = ann_rev.iloc[0], ann_rev.iloc[3]
        if latest_rev > 0 and three_yrs_ago > 0:
            rev_cagr_3yr = float(((latest_rev / three_yrs_ago) ** (1 / 3) - 1) * 100)

    # NTM forward via revenue_estimate
    ntm_growth = None
    ntm_rev = None
    n_analysts = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rev_est = t.revenue_estimate
        if rev_est is not None and "+1y" in rev_est.index:
            growth_raw = rev_est.loc["+1y", "growth"]
            if pd.notna(growth_raw):
                ntm_growth = float(growth_raw) * 100
            avg_raw = rev_est.loc["+1y", "avg"]
            if pd.notna(avg_raw):
                ntm_rev = float(avg_raw)
            na_raw = rev_est.loc["+1y", "numberOfAnalysts"]
            if pd.notna(na_raw):
                n_analysts = int(na_raw)
    except Exception:
        pass

    # Market cap, EV, EV/Revenue NTM
    market_cap = info.get("marketCap")
    ev = info.get("enterpriseValue")
    log_mcap = float(np.log10(market_cap)) if market_cap and market_cap > 0 else None
    ev_rev_ntm = (ev / ntm_rev) if (ev and ntm_rev) else None

    features = {
        "ntm_revenue_growth": ntm_growth,
        "rev_cagr_3yr": rev_cagr_3yr,
        "gross_margin": gross_margin,
        "ebitda_margin": ebitda_margin,
        "fcf_margin": fcf_margin,
        "roic": roic,
        "rd_pct_revenue": rd_pct,
        "capex_pct_revenue": capex_pct,
        "defense_revenue_pct": float(defense_pct) / 100.0,
        "log_market_cap": log_mcap,
    }
    diagnostic = {
        "ttm_revenue": ttm_rev,
        "market_cap": market_cap,
        "enterprise_value": ev,
        "ntm_revenue": ntm_rev,
        "ev_revenue_ntm": ev_rev_ntm,
        "n_analysts": n_analysts,
        "effective_tax_rate": eff_tax,
        "invested_capital": invested_capital,
        "as_of": datetime.utcnow().isoformat(),
    }

    out = {"features": features, "diagnostic": diagnostic, "ticker": ticker}
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(out, indent=2, default=str))
    return out


def build_features_dataframe(
    use_cache: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Pull features for the entire basket and return (features_df, target_series, diagnostics_df)."""
    basket = load_basket()
    tickers = [basket["target"]] + basket["peers"]
    disclosures = load_manual_disclosures()

    rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    for tk in tickers:
        d_pct = float(disclosures.get(tk, {}).get("defense_revenue_pct", 0.0))
        print(f"  pulling {tk}  (defense_pct={d_pct:.0f}%)")
        bundle = pull_ticker_features(tk, defense_pct=d_pct, cache=use_cache)
        row = dict(bundle["features"])
        row["ticker"] = tk
        rows.append(row)
        diag = dict(bundle["diagnostic"])
        diag["ticker"] = tk
        diag_rows.append(diag)
        time.sleep(0.4)

    features_df = (
        pd.DataFrame(rows)
        .set_index("ticker")
        .reindex(tickers)[FEATURE_COLUMNS]
    )
    diagnostics_df = pd.DataFrame(diag_rows).set_index("ticker").reindex(tickers)
    target = diagnostics_df["ev_revenue_ntm"].astype(float).rename("ev_revenue_ntm")
    return features_df, target, diagnostics_df


def clear_cache() -> None:
    if CACHE_DIR.exists():
        for f in CACHE_DIR.glob("*.json"):
            f.unlink()
