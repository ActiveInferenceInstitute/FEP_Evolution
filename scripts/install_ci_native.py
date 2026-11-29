"""Install the admitted Linux CI renderer using the locked project environment.

Run: PYTHONPATH=src uv run --frozen --no-sync python -m scripts.install_ci_native --help
"""

import argparse
from pathlib import Path

from synthesis.ci_bootstrap import bootstrap_native


class _Arguments(argparse.Namespace):
    profile: Path = Path("config/ci_native_tools.json")
    root: Path | None = None
    receipt: Path | None = None


def main() -> None:
    """Keep arguments narrow; provisioning remains an explicit CI-only operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument(
        "--profile", type=Path, default=Path("config/ci_native_tools.json")
    )
    _ = parser.add_argument("--root", type=Path, required=True)
    _ = parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args(namespace=_Arguments())
    if args.root is None or args.receipt is None:
        parser.error("root and receipt paths are required")
    _ = bootstrap_native(args.profile, args.root, args.receipt)


if __name__ == "__main__":
    main()
