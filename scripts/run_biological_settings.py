# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.2.6", "scipy>=1.10", "pydantic>=2.10,<3"]
# ///
# Run: uv run --frozen --no-sync python -m scripts.run_biological_settings
"""Thin orchestration for the synthetic biological settings numerical ledger."""

import sys
from pathlib import Path


def main() -> None:
    """Reserve a fresh destination before loading either study."""
    args = sys.argv[1:]
    flags = {"--config", "--output-dir", "--ensembles-config"}
    if len(args) % 2 or any(key not in flags for key in args[::2]):
        raise SystemExit(
            "usage: --config PATH --ensembles-config PATH --output-dir PATH"
        )
    options = {key: Path(value) for key, value in zip(args[::2], args[1::2])}
    output = options.get("--output-dir", Path("output/biological-settings"))
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(
            "output directory already exists, select a fresh destination"
        ) from None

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

    config = load_biological_settings(options.get("--config", DEFAULT_CONFIG))
    result = run_biological_settings(config)
    for path in save_biological_settings(result, output):
        print(path)
    ensemble = load_ensemble_config(
        options.get("--ensembles-config", DEFAULT_ENSEMBLES)
    )
    save_biological_ensembles(run_biological_ensembles(config, ensemble), output)


if __name__ == "__main__":
    main()
