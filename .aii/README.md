# .aii — InstituteOS sidecar

This folder is the committed InstituteOS sidecar for **`ActiveInferenceInstitute/FEP_Evolution`**.
It records curated institutional metadata that the GitHub
API cannot provide — identity, category, maturity, ecosystem relations, key artifacts,
provenance, and portable tasks — so InstituteOS can federate a unified view across
Institute repositories without touching this project's own content. The schema is
`aii-sidecar/v1`.

## Contents

| File | Purpose |
| --- | --- |
| [`config.yaml`](config.yaml) | Machine-readable metadata; the single source of truth. |
| [`docs/`](docs/README.md) | Sidecar documents: the [`README.md`](docs/README.md) · [`AGENTS.md`](docs/AGENTS.md) folder guides, and [`INTEGRATION.md`](docs/INTEGRATION.md) — how this repository is federated, validated, and operated through InstituteOS. |
| [`README.md`](README.md) · [`AGENTS.md`](AGENTS.md) | Human and agent guidance for this folder. |

## Repository profile

| Field | Value |
| --- | --- |
| Repository | `ActiveInferenceInstitute/FEP_Evolution` |
| Category | `research-software` |
| Status | `active` |
| Maturity | `released` |
| License | `Apache-2.0` |
| Default branch | `main` |
| Homepage | — |
| Tags | `evolutionary-ecology`, `active-inference`, `generative-models`, `coarse-graining`, `gnn`, `python` |

## Capabilities

- python-package
- tested
- gnn
- manuscript
- formal-proofs
- documentation

## Portable tasks

| Task | Command | Working directory | Description |
| --- | --- | --- | --- |
| `test` | `uv run --frozen --no-sync pytest tests/ --cov=src --cov-fail-under=90` | `.` | Run the repository test suite with its configured coverage floor. |

## Links

- **doi:** <https://doi.org/10.5281/zenodo.24522522>
- **github:** <https://github.com/ActiveInferenceInstitute/FEP_Evolution>
- **monograph:** <https://zenodo.org/records/24522522/files/fep_evolution-0.1.0.pdf>

## Validate

The authoritative validator ships in the private `aii-platform` kernel:

```bash
python -m aii_platform.aii_sidecar.validate <repo> --completeness
python -m aii_platform.aii_sidecar docs <repo> --overwrite
python -m aii_platform.aii_sidecar.run <repo> --list
```

If the private environment is unavailable, review `config.yaml` as plain YAML and
check that every declared path exists in the repository.
