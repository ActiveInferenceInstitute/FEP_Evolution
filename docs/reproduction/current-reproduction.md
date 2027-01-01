# Current reproduction and version policy

The software selection is recorded in `config/software_sources.json`, and `uv.lock` freezes its resolution. A compatibility floor does not identify the interpreter used in an execution receipt: the frozen environment, the installed distribution checks and the actual interpreter must agree before numerical or manuscript results can be admitted. The library Python floor follows the selected NumPy, SciPy and JAX releases, the admitted native renderer declares its own floor, and complete production uses the exact interpreter recorded in `.python-version`.

The package policy selects the latest stable releases observed in each package's primary PyPI metadata. The registry records the observation time, primary URL and `SHA-256` of each metadata response. A later PyPI release does not silently alter the registry or the lock. Updating a selection requires new metadata evidence, a new frozen resolution and new validation. An observation is separate from proof that an environment has installed or executed the selected software. The tables below are generated from the registry; [the counts record](../counts.md) restates the same values for the other documents to point at.

<!-- generated:software-tools -->
| Tool | Selected version | Policy |
|---|---|---|
| [Python](https://www.python.org/downloads/release/python-3152/) | `3.15.2` | `latest-stable` |
| [uv](https://pypi.org/project/uv/0.13.7/) | `0.13.7` | `latest-stable` |
| [Lean](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/lean-toolchain) | `4.36.0` | `current-upstream-pin` |
| [Mathlib](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/lake-manifest.json) | `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` | `current-upstream-pin` |
| [docxology/template](https://github.com/docxology/template/commit/b0bb1b2f8e8b97d2e4b05315b8682e25fe4df0f4) | `b0bb1b2f8e8b97d2e4b05315b8682e25fe4df0f4` | `current-upstream-pin` |
| [Pandoc](https://github.com/jgm/pandoc/releases/tag/3.14) | `3.14` | `latest-stable` |
| [Pandoc Crossref](https://github.com/lierdakil/pandoc-crossref/releases/tag/v0.3.26b) | `0.3.26` | `latest-stable` |
| [XeTeX](https://www.tug.org/texlive/) | `0.999998` | `latest-stable` |
| [BibTeX](https://www.tug.org/texlive/) | `0.99e` | `latest-stable` |
| [TeX Live](https://www.tug.org/texlive/) | `2026` | `latest-stable` |
<!-- /generated:software-tools -->

<!-- generated:software-packages -->
| Package | Selected version | Declared Python requirement |
|---|---|---|
| [basedpyright](https://pypi.org/pypi/basedpyright/json) | `1.40.2` | `>=3.10` |
| [jax](https://pypi.org/pypi/jax/json) | `0.12.0.1` | `>=3.12` |
| [jaxlib](https://pypi.org/pypi/jaxlib/json) | `0.12.0.1` | `>=3.12` |
| [matplotlib](https://pypi.org/pypi/matplotlib/json) | `3.11.2` | `>=3.11` |
| [numpy](https://pypi.org/pypi/numpy/json) | `2.5.4` | `>=3.12` |
| [packaging](https://pypi.org/pypi/packaging/json) | `26.3` | `>=3.9` |
| [pillow](https://pypi.org/pypi/pillow/json) | `13.0.0` | `>=3.11` |
| [pydantic](https://pypi.org/pypi/pydantic/json) | `2.14.3` | `>=3.10` |
| [pytest-cov](https://pypi.org/pypi/pytest-cov/json) | `7.1.0` | `>=3.9` |
| [pytest](https://pypi.org/pypi/pytest/json) | `9.2.0` | `>=3.10` |
| [ruff](https://pypi.org/pypi/ruff/json) | `0.17.4` | `>=3.7` |
| [scipy-stubs](https://pypi.org/pypi/scipy-stubs/json) | `1.18.1.1` | `>=3.12` |
| [scipy](https://pypi.org/pypi/scipy/json) | `1.18.1` | `>=3.12` |
| [typing-extensions](https://pypi.org/pypi/typing-extensions/json) | `4.16.0` | `>=3.9` |
| [pyyaml](https://pypi.org/pypi/pyyaml/json) | `6.0.3` | `>=3.8` |
| [markdown-it-py](https://pypi.org/pypi/markdown-it-py/json) | `4.2.0` | `>=3.10` |
| [pypdf](https://pypi.org/pypi/pypdf/json) | `7.0.0` | `>=3.10` |
| [defusedxml](https://pypi.org/pypi/defusedxml/json) | `0.7.1` | `>=2.7, !=3.0.*, !=3.1.*, !=3.2.*, !=3.3.*, !=3.4.*` |
<!-- /generated:software-packages -->

## Upstream source identities

The AII source identities below are frozen default-branch revisions. The native renderer is separately pinned in `config/template_source.json`. Each checkout or preserved worktree used for execution must match its declared commit and selected owner hashes.

<!-- generated:upstream-pins -->
| Source | Admitted commit | Declared version |
|---|---|---|
| [GNN](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/fe5f9cc0d717e71e3855e0029843da4cc98ef3d4) | `fe5f9cc0d717e71e3855e0029843da4cc98ef3d4` | `6.0.0` |
| [fep_formal](https://github.com/ActiveInferenceInstitute/fep_formal/tree/7a718848963203326d271d6f5bf261f1a3a71645) | `7a718848963203326d271d6f5bf261f1a3a71645` | `2.2.0` |
| [Active Inference Ontology](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/tree/bf0a5cc0a6d2e9804b98ee6475b7327384843e8a) | `bf0a5cc0a6d2e9804b98ee6475b7327384843e8a` | recorded by revision only |
| [cognitive](https://github.com/ActiveInferenceInstitute/cognitive/tree/1898b520129a200786b2f190a33da49c05762d9a) | `1898b520129a200786b2f190a33da49c05762d9a` | recorded by revision only |
| [docxology/template](https://github.com/docxology/template/tree/b0bb1b2f8e8b97d2e4b05315b8682e25fe4df0f4) | `b0bb1b2f8e8b97d2e4b05315b8682e25fe4df0f4` | recorded by revision only |
<!-- /generated:upstream-pins -->

`config/upstream_sources.json` binds GNN and formal owners; `config/ontology_concordance.json` binds the selected ontology and cognitive documents. The environment variables `GNN_ROOT`, `FEP_FORMAL_ROOT`, `COGNITIVE_ROOT` and `ACTIVE_INFERENCE_ONTOLOGY_ROOT` must point to the matching actual source trees. `FEP_TEMPLATE_ROOT` supplies the renderer source selected by `config/template_source.json`. Source pins are checked by exact revision: the checkout HEAD must equal the pinned commit, and the selected file hashes must then match. A branch name or a descendant of the pin does not qualify. Use an existing checkout only when its HEAD equals the pin. A shared upstream checkout that has moved past a pin must not be reused or reset in place; supply a detached worktree at the pinned revision instead (for example `git -C <upstream> worktree add --detach <path> <pinned commit>`, with the commit read from the table above) and point the matching root variable at it. If a recorded worktree has moved or been retired, verify a replacement against the same pin before changing the root variable.

The formal compiler policy follows the admitted upstream's compatible toolchain, the Lean and Mathlib rows of the tools table and the `lean_toolchain` and `mathlib_revision` keys of `config/upstream_sources.json`. This is an upstream compatibility pin, with its own source evidence; it is not an assertion that the pinned compiler is the newest release globally. Use **`FEP_FORMAL_LEAN_BIN`** for the actual external Lean executable. The runner checks its reported compiler version and the manifest-bound dependency revisions. Set `FEP_FORMAL_LAKE_PACKAGES` to a preserved, version-matched Lake package store when the admitted source checkout has a different local cache. The runner verifies every dependency HEAD against the source manifest and compiles the project modules into fresh output. See [the formal reproduction guide](../../formal/README.md).

## Verify a release candidate

After setup, use a new output directory and run the repository-owned gate on the exact candidate checkout.

```sh
FEP_OUTPUT_DIR=/approved/path/new-release-run PYTHONPATH=src \
  uv run --frozen --no-sync python -m scripts.verify release
```

This runs the offline lock check, Ruff lint and formatting, the locked type baseline ([type checking](../development/type-checking.md)) and full reproduction. Reproduction includes test coverage, native GNN and Lean, rendering and the receipt and manuscript validators. The gate checks that numbered figures and captioned tables resolve to clickable destinations in the PDF and verifies the linked graphical concordances. It writes `release-gate.json` only after successful verification. The gate records the checkout HEAD and its Git tree, verifies that the worktree and scientific-source digests are stable, and binds the stage logs, reproduction receipt and PDF. The worktree digest includes tracked and nonignored untracked paths. Treat dirty runs as development evidence and verify a clean committed candidate for publication.

Review `manuscript.pdf` from that release directory at the recorded digest. The older chapter PDFs and `project_combined.pdf` under `output/pdf/` come from the exploratory renderer.

For numerical checks on the active installed interpreter, run `PYTHONPATH=src uv run --frozen --no-sync python -m scripts.verify numerical`. The Python compatibility matrix can be run locally with the same command in each prepared interpreter environment. The full numerical and native GitHub Actions workflows are manual and provide optional evidence for their hosted environments; the path-filtered pull-request advisory workflow reports the numerical entry point under distinct non-required check names.

The lower-level producer and validators remain available for development and artifact inspection.

```sh
uv run --frozen --no-sync pytest tests/ --cov=src --cov-fail-under=90
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.reproduce
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.check_receipt
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.check_manuscript
```

The reproduction also writes `foraging-study.json`, `foraging-study.npz` and `figures/foraging-leaving-rules.{pdf,png,svg}` from the committed table `data/empirical/webb2025_patches.npz`, after checking that `data/empirical/webb2025_provenance.json` describes that table and the current parser `src/synthesis/foraging_records.py`. It reads no raw records, so `WEBB_FORAGING_ROOT` is not a prerequisite. That variable is read only by `scripts.derive_webb_patches` to regenerate the table.

Use the uv release of the tools table with the frozen project environment and the integration extra, which supplies JAX for native GNN execution. The reproduction also requires the admitted `docxology/template` tree selected by `config/template_source.json` through `FEP_TEMPLATE_ROOT`, and the declared Pandoc, Pandoc Crossref, BibTeX and XeLaTeX versions, the admitted external Lean toolchain and built manifest-pinned external formal dependencies. Missing or mismatched required capabilities cause failure. The formal runner freshly compiles the project import closure while retaining separate provenance for external Mathlib artifacts.

Retain each run in a new output location, with `FEP_OUTPUT_DIR` selecting that location for the project scripts, and place `COVERAGE_FILE` beneath it. Check each actual Python prefix in the runtime receipt. Keep the successful local gate, reproduction and visual-review receipts for the exact candidate. Use the [integration and closeout workflow](../development/workflow.md#integration-and-closeout) for the exact merged tree, main smoke, artifact delivery and retirement. Record any hosted workflow result separately, including whether GitHub assigned a runner.

The bounded `scripts.run_synthesis_audit` entry point requires every root and an explicit output directory. It checks GNN execution and the ontology concordance, while its formal portion records source admission. Actual theorem admission requires the separate Lean build and its compiler, axiom and negative-control receipts. None of these entry points installs dependencies, fetches upstream code or automatically repins revisions.

## Rendering stack

The declared rendering stack is the Pandoc, Pandoc Crossref, XeTeX, BibTeX and TeX Live rows of the tools table. Each version is the latest official release observed when the registry was written, as that row's authority link records. These are selected tool versions, not a promise that another host has the same installed TeX packages. The full reproduction must still execute and validate its own document build.

The native renderer is the commit recorded in `config/template_source.json` ([template rendering](../manuscript/template-rendering.md)). Its source hashes and actual imported modules are retained in `template-rendering.json`. Native executable paths, binary `SHA-256` hashes and full version output are checked before and after reproduction and retained in `template-native-tools.json`. The verifier checks that the Pandoc Crossref release was built with the selected Pandoc API as well as the TeX Live year declarations.

## Which evidence belongs to each result?

The [evidence index](../../src/synthesis/study_scope.py) in the receipt's `scope`
groups results by study. Each result specifies its evidence class, inventory,
path and digest. A slash-prefixed result selects a field in a retained JSON
summary. Array keys select members of numerical archives. Descriptions identify
the role of complete artifacts. The index identifies scientific comparisons,
rather than cataloguing every intermediate array.

Read the index offline from a completed run. The reader checks the source-defined
study list, evidence classes and digest bindings inside the receipt. Use the
full receipt checker above to compare those bindings with the actual files,
replay the study checks and establish current-source acceptance.

```sh
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.study_scope "$FEP_OUTPUT_DIR/receipt.json"
```

In the patch-foraging study, observed residence medians describe measured
patches. Leaving scores compare model predictions with withheld observations
from sessions and animals. Recovery uses simulated decisions. Censored and
extended residence predictions are simulations even when their parameters
come from measured records. The results establish no fitness, inheritance,
reproduction or animal belief-computation claim.

For an older receipt, pass `--historical` to the same reader. It reports absent
per-study evidence explicitly when the old receipt omits scope or uses prose.
It neither changes that receipt nor admits it as current evidence. Retain the
original source revision and verification record with historical artifacts.

## Monochrome command listings

Pandoc consumers can retain Bash language tags and opt into the listing hook
in [the project header](../../scripts/manuscript_header.tex) through their
admitted LaTeX header input. The hook suppresses token color only inside
`Highlighting`. It leaves link colors and command escapes intact. A small space reserve
keeps the short continuation and its arguments on the same page. Check the
actual renderer with the [text and print regression](../../tests/test_print_listings.py)
and inspect the exported pages containing the commands after each render.
