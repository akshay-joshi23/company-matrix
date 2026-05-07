"""Command-line entry point: `valuation-matrix --target LASR`."""
from __future__ import annotations

import argparse
from pathlib import Path

from .report import generate_report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="valuation-matrix",
        description="Run the matrix-based valuation pipeline and generate a per-ticker REPORT.md.",
    )
    parser.add_argument(
        "--target",
        default="LASR",
        help="Target ticker (must be in data/tickers.yaml). Default: LASR.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Where to write the report. Default: examples/<target_lowercase>/.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Skip the on-disk cache and re-pull from yfinance.",
    )
    args = parser.parse_args(argv)

    out = Path(args.output_dir) if args.output_dir else None
    path = generate_report(
        target_ticker=args.target.upper(),
        output_dir=out,
        use_cache=not args.no_cache,
    )
    print(f"\nReport written: {path}")


if __name__ == "__main__":
    main()
