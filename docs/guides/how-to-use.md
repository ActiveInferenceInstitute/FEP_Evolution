# Using FEP Evolution

Run commands from the repository root. The maintained scientific implementation is `src/synthesis/`; the manuscript uses the matching domains of the domain registry and source-bound registries. [README](../../README.md) gives the overview, [architecture](../development/architecture.md) describes ownership and [examples](examples.md) separates focused studies from complete reproduction.

## Prepare the actual inputs

Use the exact interpreter and installed distributions selected in [config/software_sources.json](../../config/software_sources.json), with resolution frozen by `uv.lock`. The production interpreter is the one in `.python-version`, and the selected tool versions are generated in [current reproduction](../reproduction/current-reproduction.md). The library floor in `pyproject.toml` and the native renderer's floor are compatibility floors, not the production interpreter identity.

Prepare the environment with the integration extra and development group from the repository root:

```sh
uv sync --frozen --extra integration --group dev
```

This command prepares dependencies; it is not a scientific validation run. The environment policy is in [the reproduction guide](../reproduction/current-reproduction.md). No project entry point fetches, installs or repins upstream sources automatically.

Bind the following to actual matching checkouts and executables:

| Variable | Required value |
|---|---|
| `GNN_ROOT` | GNN checkout matching the GNN revision and owner hashes in `config/upstream_sources.json`. |
| `FEP_FORMAL_ROOT` | FEP_Formal checkout matching its admitted revision and owner hashes. |
| `COGNITIVE_ROOT` | Cognitive source tree matching `config/ontology_concordance.json`. |
| `ACTIVE_INFERENCE_ONTOLOGY_ROOT` | Ontology source tree matching that concordance. |
| `FEP_TEMPLATE_ROOT` | Template checkout matching `config/template_source.json`. |
| `FEP_FORMAL_LEAN_BIN` | Actual compatible Lean executable; external Mathlib dependencies must match the upstream manifest. |
| `FEP_FORMAL_LAKE_PACKAGES` | Optional separately prepared Lake package store. Set it when the admitted formal checkout lacks the required local cache and verify its dependency revisions against the upstream manifest. |
| `WEBB_FORAGING_ROOT` | Optional. Directory of the per-animal Webb et al. archives (`W*.zip`). Only `scripts.derive_webb_patches` reads it; the committed derived table needs no raw data. |
| `FEP_OUTPUT_DIR` | A new, empty directory for the full gate. Select the same reproduction output when running either low-level post-build check. |

Set `PYTHONPATH` to include the repository's `src` directory when using `synthesis` imports or focused modules that import that package. Pytest's configured source path does not configure every standalone Python command. From the repository root, `PYTHONPATH=src` supplies the maintained package for the payloads below. Preserve any other paths required by the qualified environment.

For a standalone coverage run, place `COVERAGE_FILE` beneath that run’s approved output directory. The full producer sets its own coverage destination beneath `FEP_OUTPUT_DIR`.

The full build additionally needs the declared Pandoc, Pandoc Crossref, XeLaTeX and BibTeX tools and the compatible prepared formal dependency cache. See [formal/README.md](../../formal/README.md) and [the native rendering contract](../manuscript/template-rendering.md).

## Verify a release candidate

Run the gate from a prepared environment on the exact candidate checkout. A full run is long, so start it where a hung or interrupted process can be resumed or restarted into a new output directory.

```sh
FEP_OUTPUT_DIR=/approved/path/new-release-run PYTHONPATH=src \
  uv run --frozen --no-sync python -m scripts.verify release
```

Select a fresh destination for every attempt. The gate checks the offline lock, Ruff lint and formatting, the locked finite-core type baseline and the full native reproduction. A successful run writes `release-gate.json` with the checkout HEAD and its Git tree, verified worktree and scientific-source digests, reproduction receipt and PDF hashes, and stage logs. A dirty-worktree run is development evidence. Use a clean committed checkout for publication. Review the actual PDF and figures and bind that review to the PDF hash. The local gate supplies release acceptance. Follow the [integration and closeout workflow](../development/workflow.md#integration-and-closeout) to verify the merged tree and copy the reviewed PDF. Hosted runs provide optional compatibility evidence.

## Run focused numerical validation

```sh
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.verify numerical
```

This mode checks the lock and numerical quality gates, then runs tests with the coverage floor. It uses the active installed interpreter and checks the locked type baseline on the selected production minor. To check multiple supported minors, prepare a separate frozen environment for each and select its installed interpreter with `uv run --python`.

## Use the lower-level producer and validators

For development or artifact inspection, these commands remain available.

```sh
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.reproduce
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.check_receipt
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.check_manuscript
```

Without `FEP_OUTPUT_DIR`, the default is `output/revision`. Use a fresh named run directory for publication builds. Reproduction retires a prior success receipt before starting; native renderer reruns preserve owned rendering files in a sibling history. That preservation does not make an occupied focused-study destination acceptable: focused producers that require a fresh directory reject it. Never remove old artifacts merely to make a command pass.

The final `receipt.json` must report success and match current source/output hashes. A PDF, an earlier success receipt or a current dependency table alone is insufficient. Review the actual figures and PDF after the automated checks.

## Derive the foraging table

The freely moving mouse foraging records (Webb et al., license `CC-BY-4.0`, [10.5281/zenodo.15104572](https://doi.org/10.5281/zenodo.15104572)) are the only measured data. The raw archives stay outside the repository. Download them into a directory outside the checkout, bind `WEBB_FORAGING_ROOT` to it and derive the table:

```sh
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.derive_webb_patches \
  --raw "$WEBB_FORAGING_ROOT" --output-dir data/empirical --force
```

The script reads each archive without extracting it, reports an archive that does not open as unreadable and omits its sessions. The retained products are `data/empirical/webb2025_patches.npz` (per-patch arrays), `data/empirical/webb2025_provenance.json` (archive checksums, counts, exclusions by reason, thresholds, per-session outcomes, parser and table digests) and `data/empirical/README.md` (attribution, license, columns). Read the table with `synthesis.foraging_records.load_patch_table`. [Foraging records](../research/methods/foraging-records.md) specify the format and exclusions and [leaving-rule models](../research/methods/foraging-models.md) the comparison. The study is behavioral and concerns leaving decisions only. Full reproduction does not read the raw records.

## Inspect the retained products

| Product | What it records |
|---|---|
| `manuscript.pdf`, `.tex`, `.aux`, `.bbl` and native logs | Actual compiled publication (cover, graphical concordances, Abstract, contents, body and supplements) and linked equation/citation destinations. |
| `manuscript.md`, `manuscript-variables.json`, `references.bib` | Reconstructable manuscript text, ordered registry uses and generated bibliography source. |
| `experiment.npz`, `extensions.npz`, `bridges.npz`, `population-validation.npz` | Baseline, planning/learning, reproductive-summary and independently enumerated population controls. |
| Biological ledgers/arrays, `renormalization.*`, `synaptic-study.*` | Declared inheritance settings, finite replicate populations, the generator hierarchy with its certified generator-defect error ceiling, and conditional sequence-learning diagnostics. |
| `ecosystem/` | Exact and sampled shared-resource census laws, including the [signed physical cue comparison](../research/methods/ecosystem-methods.md#physical-cue-interventions-under-a-fixed-controller). |
| `switching/` | Finite-history abundance and switching controls. |
| `rg-memory/` | Projected dynamics, survivor conditioning and the [coarse filtering error budget](../research/methods/finite-rg-memory-derivation.md#coarse-filtering-with-a-physical-observation-law). A focused `scripts.run_rg_memory` run that fails keeps its partial products and writes `failure.json` with the stage, error type, message and local source hashes. |
| `foraging-study.json`, `foraging-study.npz` | Held-out comparison of the leaving rules on the committed foraging table: scores, calibration, sensitivity analyses, recovery and fit counts in the summary, the arrays bound by digest, and the provenance excerpt of the table. Produced from the committed table without `WEBB_FORAGING_ROOT`. |
| `figures/foraging-leaving-rules.pdf`, `.png`, `.svg` | Loss comparison, calibration curves and simulated median stays of the leaving rules. |
| `operator-witness.json`, `operator-witness.npz` | Classical channel embedding and separate order-sensitive protocol. |
| `figures/`, `atlas/`, `gnn-audit/`, `formal/` | Exported graphics, offline atlas, the all-model GNN audit (every authored model, including the first-exit, paired-survey and filter-channel arrays; the files are listed in [counts](../counts.md)) and native theorem/negative-control evidence. |
| `tests.xml`, `coverage.json`, `tests.log` | The test and coverage record of the reproduction run. |
| `template-rendering.json`, `template-native-tools.json`, `receipt.json` | Source/module custody, actual executable identities and final source-bound status. |
| `release-gate.json` and stage logs | Local verification verdict, checkout HEAD tree, worktree and scientific-source digests, and verified receipt and PDF identities. |

Population sizes, replicate counts and time grids come from the retained configurations, not fixed numbers in this guide. Generated arrays are synthetic; the derived foraging table in `data/empirical` is the only measured data and supports a behavioral comparison of leaving rules only. Any other empirical use requires measured variables, an identifiable observation/reproductive model and an appropriate evaluation design.
