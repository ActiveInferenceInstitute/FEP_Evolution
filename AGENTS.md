# fep_evolution — agent guide

Finite active inference, evolutionary dynamics, and a reproducible synthesis
with explicit assumptions (Python package `fep-evolution`). See
[`README.md`](README.md), [`docs/architecture.md`](docs/development/architecture.md), and
[`docs/workflow.md`](docs/development/workflow.md).

## Layout

- `src/` — implementation (`src/synthesis` is canonical; see [`src/AGENTS.md`](src/AGENTS.md)).
- `tests/` — test suite.
- `scripts/` — reproduction, verification and focused-producer entry points ([`scripts/README.md`](scripts/README.md)).
- `formal/` — formal (Lean) surface.
- `actinf_varsynth/` — historical exploratory Lean project with Python bindings, kept for its build checks and reference material ([`actinf_varsynth/README.md`](actinf_varsynth/README.md)).
- `models/` — the authored GNN models; their files, kinds and counts are generated in [`docs/counts.md`](docs/counts.md).
- `config/` — declared designs, source pins, reference registry.
- `docs/manuscript/sections/` — manuscript templates; numerals and math come from registry tokens only.
- `docs/` — usage, architecture and workflow guides, method notes and scholarship ledgers, indexed in [`README.md`](README.md).
- `data/` — reference data and the empirical table.
- `repo_utilities/` — housekeeping helpers: glossary generation, markdown validation, and build and cleanup wrappers ([`repo_utilities/README.md`](repo_utilities/README.md)).
- `.github/` — CI workflows, issue and pull-request templates, Dependabot configuration.
- `data/empirical/` — the derived per-patch table, provenance and attribution for the public Webb et al. mouse foraging records; raw recordings never enter the repository (`WEBB_FORAGING_ROOT`, `scripts/derive_webb_patches.py`). The study is behavioral and concerns leaving decisions only.

## Commands

- `PYTHONPATH=src uv run --frozen --no-sync python -m scripts.verify release` with a fresh `FEP_OUTPUT_DIR` and the admitted dependencies
- `PYTHONPATH=src uv run --frozen --no-sync python -m scripts.verify numerical`
- `uv run --frozen --no-sync pytest tests/ --cov=src --cov-fail-under=90`
- `uv run --frozen --no-sync python -m scripts.reproduce`
- `uv run --frozen --no-sync python -m scripts.check_receipt`
- `uv run --frozen --no-sync python -m scripts.check_manuscript`

## Runtime authority

- Keep the native reproduction runtime in `.python-version` and `config/software_sources.json` in step with `uv.lock`. The native pipeline uses the exact qualified interpreter and package versions recorded there.
- The library Python floor is declared in `pyproject.toml` and checked separately by the numerical CI matrix. Do not infer a native renderer runtime from that floor.

## Rules

- Docs state no count, version, pin, threshold or result by hand. Point to [`docs/counts.json`](docs/counts.json), to a generated block (`<!-- generated:NAME -->`, written by `python -m synthesis.doc_tables`) or to the config file that owns the value. Regenerate the counts file with `python -m synthesis.doc_counts`; tests regenerate each and fail on a difference, and the docs gate rejects a stray number or spelled quantity in prose.
- The abstract in [`CITATION.cff`](CITATION.cff) and the description in [`.zenodo.json`](.zenodo.json) are the monograph's own abstract. Rewrite them from a rendered manuscript with `python -m synthesis.metadata_abstract OUTPUT`; the manuscript build and its check fail when either copy differs from the rendered abstract.

- Install with `uv sync --frozen --extra integration --group dev`, as in the [README](README.md#install-and-reproduce), and run with `--frozen --no-sync` so the lockfile is authoritative.
- Keep coverage at or above the configured floor and keep the receipt and manuscript checks passing. Use the full offline gate for release acceptance and verify the exact integrated revision through the [release workflow](docs/development/workflow.md). Hosted workflows provide optional compatibility evidence.
- Keep `formal/` in step with `src/`; the formal surface is expected to track the implementation.
