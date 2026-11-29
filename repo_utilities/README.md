# Repository Utilities

Housekeeping helpers for this repository. The scientific build itself lives in `scripts/`; see the root [README](../README.md) and [scripts README](../scripts/README.md) for the reproduction commands.

## Scripts Overview

### Core Utilities

- **`render_pdf.sh`** - Compatibility entry point that runs the documented build (`uv run --frozen --extra integration python -m scripts.reproduce`). It writes `output/revision/` unless `FEP_OUTPUT_DIR` selects another directory, and it requires the full pipeline (configuration, registries, upstream GNN, Lean, Pandoc/XeLaTeX). Failures stop execution.
- **`open_manuscript.sh`** - Opens the built `manuscript.pdf`: `$FEP_OUTPUT_DIR`, then `output/revision/`, then the retained `output/biology-20261016-final/` run, then the legacy `output/pdf/project_combined.pdf`.
- **`clean_output.sh`** - Removes the `output/` and `latex/` trees. Retained runs and receipts live there, so copy anything you still need first.
- **`check_optional_tools.sh`** - Reports missing optional external tools (`lake`, `pdflatex`, `wkhtmltopdf`); always exits 0.
- **`generate_glossary.py`** - Generates the API glossary table from source code. `FEP_GLOSSARY_REPO_ROOT` selects the repository to parse.
- **`validate_markdown.py`** - Validates markdown sources: references, images, math, and symbol usage.

## Usage

### Build and inspect the manuscript

```bash
# Full reproduction (writes output/revision/ or $FEP_OUTPUT_DIR)
./repo_utilities/render_pdf.sh

# Open the built PDF
./repo_utilities/open_manuscript.sh pdf

# List the manuscript versions that resolve in this checkout
./repo_utilities/open_manuscript.sh list
```

### Utility checks

```bash
./repo_utilities/clean_output.sh              # removes output/ and latex/
uv run python repo_utilities/validate_markdown.py
./repo_utilities/check_optional_tools.sh
```

## Notes

The build produces `manuscript.pdf`, `manuscript.md`, `manuscript.tex`, figures, arrays, and a receipt under the selected output directory.

Troubleshooting means reading the failure output of the build itself: the reproduction command reports missing capabilities (upstream checkouts, pinned Lean, Pandoc, XeLaTeX, fonts) and fails rather than degrading. Checks after a build:

```bash
uv run --frozen --no-sync python -m scripts.check_receipt
uv run --frozen --no-sync python -m scripts.check_manuscript
```
