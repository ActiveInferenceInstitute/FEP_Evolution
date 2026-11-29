# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.2.6", "scipy>=1.10", "pydantic>=2.10,<3"]
# ///
# Run: uv run --frozen --no-sync python -m scripts.run_biological_settings
"""Thin orchestration for the synthetic biological settings numerical ledger."""

import sys
from pathlib import Path

from src.synthesis.biological_ensembles import (
    DEFAULT_ENSEMBLES,
    load_ensemble_config,
    run_biological_ensembles,
    save_biological_ensembles,
)
from src.synthesis.biological_settings import (
    DEFAULT_CONFIG,
    load_biological_settings,
    run_biological_settings,
    save_biological_settings,
)


def main() -> None:
    """Accept optional config and output-directory flags without extra dependencies."""
    args = sys.argv[1:]
    options = {
        "--config": DEFAULT_CONFIG,
        "--output-dir": Path("output/biological-settings"),
        "--ensembles-config": DEFAULT_ENSEMBLES,
    }
    if len(args) % 2 or any(key not in options for key in args[::2]):
        raise SystemExit(
            "usage: --config PATH --ensembles-config PATH --output-dir PATH"
        )
    options.update({key: Path(value) for key, value in zip(args[::2], args[1::2])})
    config = load_biological_settings(options["--config"])
    result = run_biological_settings(config)
    for path in save_biological_settings(result, options["--output-dir"]):
        print(path)
    save_biological_ensembles(
        run_biological_ensembles(
            config, load_ensemble_config(options["--ensembles-config"])
        ),
        options["--output-dir"],
    )


if __name__ == "__main__":
    main()
