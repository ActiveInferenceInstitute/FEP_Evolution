# Finite methods and focused studies

The examples below expose different parts of the canonical implementation. They use supplied synthetic laws and do not estimate biological parameters. The exception is the behavioral leaving-rule comparison on public mouse foraging records ([foraging records](../research/methods/foraging-records.md), [leaving-rule models](../research/methods/foraging-models.md)). Full publication reproduction remains the command in [usage guide](how-to-use.md).

## Independent finite identities

With the repository's `src` directory on the Python path, the maintained package can be imported as `synthesis`:

```python
import numpy as np
from synthesis.probability import bayes_update, variational_free_energy
from synthesis.selection import price_partition, replicator_mutator

posterior, log_evidence = bayes_update([0.25, 0.75], [0.8, 0.2])
np.testing.assert_allclose(posterior, [4 / 7, 3 / 7])
assert (
    abs(variational_free_energy(posterior, [0.25, 0.75], [0.8, 0.2]) + log_evidence)
    < 1e-12
)

price = price_partition([0.5, 0.5], [1, 3], [0, 1])
assert abs(price.selection - 0.25) < 1e-12

mutated = replicator_mutator([0.5, 0.5], np.log([1, 3]), [[0.99, 0.01], [0.01, 0.99]])
```

These probability and population operations are reference methods. They do not replace native GNN posterior or action-score execution in a production controller. Normalized selection also leaves an absolute reproductive scale unidentified; [the identifiability note](../research/selection-identifiability.md) explains the measurement consequence.

## Focused command payloads

Use the frozen prepared environment and the admitted sources required by each producer. The examples write below `FEP_OUTPUT_DIR`, a new directory chosen for the run; the focused producers refuse an occupied destination.

```sh
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.run_biological_settings \
  --output-dir "$FEP_OUTPUT_DIR/biological-settings"

FEP_ECOSYSTEM_OUTPUT_DIR="$FEP_OUTPUT_DIR/ecosystem" \
  PYTHONPATH=src uv run --frozen --no-sync python -m scripts.run_ecosystem

PYTHONPATH=src uv run --frozen --no-sync python -m scripts.run_rg_memory \
  --output-dir "$FEP_OUTPUT_DIR/rg-memory-study"

FEP_GNN_AUDIT_OUTPUT_DIR="$FEP_OUTPUT_DIR/gnn-model-audit" \
  PYTHONPATH=src uv run --frozen --no-sync python -m scripts.audit_gnn_models
```

| Producer | Required scientific input | Evidence boundary |
|---|---|---|
| Biological settings | Admitted GNN execution and the biological/ensemble configurations | Gaussian reference responses, explicit clonal transmission and finite synthetic replicate populations. |
| Ecosystem | `GNN_ROOT`, authored ecosystem model and ecological configuration | Persistent shared resource plus inherited type count; no continuing private-memory or general ecosystem claim. |
| RG memory | Generator and memory configurations | Full finite projection, initial forcing, Volterra and resolvent controls, survivor conditioning and coarse filtering; no native GNN calls or biological particular-partition discovery. |
| Foraging records | `WEBB_FORAGING_ROOT` holding the public archives, then `scripts.derive_webb_patches` | Per-patch table and provenance of measured mouse behavior; a behavioral test of leaving rules only, with no inheritance, reproduction or fitness information. |
| All-model GNN audit | `GNN_ROOT` and every authored model | Actual parser/extractor and posterior/score operations in a separate epoch; not a Lean proof or empirical validation. |

The biological-settings, RG, ecosystem and model-audit producers require a destination that does not yet exist. The biological-settings command reserves its directory before reading inputs and leaves it in place on failure. Use fresh directories for all focused studies to preserve their source cut. A failed RG-memory run keeps its partial products and writes `failure.json` (stage, error type, message and local source hashes) beside them, then exits nonzero, so a failed directory cannot be mistaken for a fresh success. A focused success does not stand in for the complete manuscript receipt.

The phenotype-switching application is run by full reproduction and specified in [its Methods](../manuscript/sections/03f_switching_methods.md), [Results](../manuscript/sections/04e_switching_results.md), [methods note](../research/methods/switching-methods.md) and [configuration](../../config/switching.json); it has no separate command. The paired exit survey and first-exit observation models run inside the all-model audit and full reproduction. The atlas producer requires every AII source root in the [environment table](../../README.md#install-and-reproduce) and retains source admission for the formal component; actual theorem admission still belongs to the Lean gate.

[The domain showcase](examples-showcase.md) maps each classical construction to its actual manuscript and configuration. [The scripts guide](../../scripts/README.md) lists orchestration and post-build contracts.
