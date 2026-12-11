# InstituteOS integration — FEP_Evolution

## Identity

| Field | Value |
| --- | --- |
| Repository | `ActiveInferenceInstitute/FEP_Evolution` |
| Affiliation | `institute` |
| Category | `research-software` |
| Status | `active` |
| Maturity | `released` |
| Steward | Active Inference Institute |
| Default branch | `main` |
| Current release | 0.1.0 |
| License | `Apache-2.0` |
| Citation | Friedman, D. A. Recovering Classical Evolutionary Ecology from Generative Models (FEP_Evolution 0.1.0). |

## Federation

| Setting | Value |
| --- | --- |
| Dashboard mode | `repos` |
| Analytics | `true` |
| Dashboard | `true` |
| Sync policy | `pull` |
| Registries | — |
| Tags | evolutionary-ecology, active-inference, generative-models, coarse-graining, gnn, python |

## Ecosystem relations

| Repository | Relation | Note |
| --- | --- | --- |
| `ActiveInferenceInstitute/InstituteOS` | `referenced-by` | Federated via the InstituteOS .aii manifest. |
| `ActiveInferenceInstitute/Generalized_Notation_Notation` | `depends-on` | Reads authored GNN models through the pinned v6.0.0 source; pin in config/upstream_sources.json. |

## Key artifacts

| Path | Kind | Description |
| --- | --- | --- |
| `README.md` | `doc` | Monograph overview, findings and reproduction entry points. |
| `CITATION.cff` | `citation` | Citation metadata. |
| `LICENSE` | `doc` | Apache-2.0 license. |
| `AGENTS.md` | `doc` | Agent guidance and the repository gate contract. |
| `pyproject.toml` | `code` | Python package configuration (distribution fep-evolution). |
| `src` | `code` | Source package for the numerical synthesis and analyses. |
| `models` | `data` | Authored GNN models behind the results. |
| `tests` | `test` | Test suite, including count, receipt and manuscript checks. |
| `docs` | `doc` | Documentation tree, including the reproduction record. |
| `formal` | `data` | Formal proofs and crosswalk material. |
| `config` | `data` | Declared upstream pins and study configuration. |
| `scripts` | `code` | Reproduction, verification and release utilities. |

## Portable tasks

| Task | Command | Working directory | Description |
| --- | --- | --- | --- |
| `test` | `uv run --frozen --no-sync pytest tests/ --cov=src --cov-fail-under=90` | `.` | Run the repository test suite with its configured coverage floor. |

## Validation

```bash
python -m aii_platform.aii_sidecar.validate <repo> --completeness
python -m aii_platform.aii_sidecar docs <repo> --overwrite
python -m aii_platform.aii_sidecar.run <repo> --list
```

The sidecar is valid when `validate` prints `OK` and reports no missing artifact,
manifest, link, or declared-doc path. Completeness is a curation target, not a
runtime requirement.

## Data boundary

This sidecar carries metadata only. It does not grant execution permission, does not
replace the repository's own documentation, and must not be used to move private
content into a public repository. Task execution is limited to trusted checkouts.
