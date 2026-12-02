# Documentation contracts

Each guide states what the code and configuration do today and nothing else. This page lists the facts the guides rely on, where each fact is owned, and the pitfalls a reader or author should keep in mind. The reading order starts at the [README](../../README.md), which links every guide.

| Fact | Owner | Guides that state it |
|---|---|---|
| GNN and fep_formal revisions, versions, Lean toolchain and Mathlib commit | [config/upstream_sources.json](../../config/upstream_sources.json) | README, usage guide, [current reproduction](../reproduction/current-reproduction.md), [current upstream citations](../reproduction/current-upstream-citations.md), [formal guide](../../formal/README.md) |
| Ontology and cognitive revisions and document hashes | [config/ontology_concordance.json](../../config/ontology_concordance.json) | [ontology concordance](../reproduction/ontology-concordance.md), current reproduction |
| Renderer source revision and owner hashes | [config/template_source.json](../../config/template_source.json) | [template rendering](../manuscript/template-rendering.md), current reproduction |
| Interpreter, uv and package selections | [config/software_sources.json](../../config/software_sources.json), `.python-version`, `uv.lock` | README, usage guide, current reproduction, [type checking](type-checking.md) |
| Hosted renderer closure for Linux | [config/ci_native_tools.json](../../config/ci_native_tools.json) | [native CI](native-ci.md) |
| Style and type file selections | [config/verification_paths.json](../../config/verification_paths.json) and `.basedpyright/baseline.json` | type checking, [scripts guide](../../scripts/README.md) |
| Study designs | `config/experiment.json`, `biological_settings.json`, `biological_ensembles.json`, `ecosystem.json`, `switching.json`, `synaptic.json`, `renormalization.json`, `rg_memory.json` | method notes and the manuscript |
| Source order and domain structure | [config/manuscript_order.json](../../config/manuscript_order.json), [config/concordance_domains.json](../../config/concordance_domains.json) | [manuscript domains](../manuscript/manuscript-domains.md), [IMRAD structure](../manuscript/imrad-structure.md) |
| Command names, flags and environment variables | `scripts/verify.py`, `reproduce.py`, `check_receipt.py`, `check_manuscript.py`, `run_*.py`, `audit_gnn_models.py`, `build_information_atlas.py`, `install_ci_native.py` | HOW_TO_USE, EXAMPLES, scripts guide |
| Retained product names | `src/synthesis/reproduction_products.py` and `scripts/reproduce.py` | usage guide |

## Interpretation rules the guides keep

- A normalized selection or Bayes match does not identify absolute productivity or the weight of an absent type; [selection identifiability](../research/selection-identifiability.md) states the support and scale boundary and the separate descendant-transmission problem.
- Standalone focused modules import `synthesis`, but pytest's source path does not configure ordinary Python processes. The guides supply `PYTHONPATH=src` explicitly and distinguish it from native GNN implementation ownership.
- The library Python floor, the native renderer floor and the production interpreter are different statements; [current reproduction](../reproduction/current-reproduction.md) keeps them apart.
- A bounded offline producer is not the full reproduction. Full reproduction is a separate, long-running command with its own fresh output directory.
- Counts of figures, replicates, theorems and tests come from configuration and receipts, not from fixed numbers in prose.
- Retained artifacts document their own source cut. A PDF from an earlier cut is evidence for that cut only.
- The shell examples are payloads to run from the repository root.
