"""Command-line entry point for the SGO-CBR experiments.

Usage:
    python run.py                    # Full pipeline (Stages I + II + III)
    python run.py --smoke            # Fast smoke check with tiny settings
    python run.py --bench-only       # Stage I only
    python run.py --cbr-only         # Stages II + III only
    python run.py --config my.json   # Custom config path
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline import main  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run SGO-CBR research experiments"
    )
    parser.add_argument(
        "--config", type=Path,
        default=Path(__file__).resolve().parent / "config.json",
        help="Path to a JSON config file (default: config.json beside run.py)",
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help="Run a fast end-to-end check with config_smoke.json",
    )
    parser.add_argument(
        "--bench-only", action="store_true",
        help="Run Stage I only (benchmark functions)",
    )
    parser.add_argument(
        "--cbr-only", action="store_true",
        help="Run Stages II and III only (CBR experiments)",
    )
    args = parser.parse_args()

    if args.bench_only and args.cbr_only:
        parser.error("Choose at most one of --bench-only and --cbr-only")

    here = Path(__file__).resolve().parent
    config_path = here / "config_smoke.json" if args.smoke else args.config

    main(
        config_path,
        run_bench=not args.cbr_only,
        run_cbr=not args.bench_only,
        enforce=not args.smoke,
    )