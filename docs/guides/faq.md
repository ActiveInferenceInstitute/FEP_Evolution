# Questions

## Is this empirical validation of the Free Energy Principle?

No. It is a finite mathematical and synthetic computational synthesis with explicit assumptions. A single behavioral comparison of leaving rules uses public mouse foraging records ([foraging records](../research/methods/foraging-records.md)); it tests a decision rule and carries no inheritance, reproduction, fitness or neural claim. The manuscript proposes an empirical design for the rest.

## Are fitness and negative expected free energy identical?

Not in the implementation. An external reproductive map connects behavior to offspring factors. Preferences and fitness are separate quantities.

## Does Lean prove the Python implementation?

No. It proves the exact finite-law propositions in the formal target. Numerical tests and actual GNN execution are separate checks.

## Can tests run without upstream repositories?

Standalone numerical tests can. Integration and reproduction use the admitted GNN, fep_formal, cognitive, Active Inference Ontology, and template sources as required by the selected stage. The full release also requires the pinned Lean and native PDF toolchains. See [current reproduction](../reproduction/current-reproduction.md).

## Which outputs are current?

Use `manuscript.pdf` and its matching source-bound `receipt.json` from the release directory selected by `FEP_OUTPUT_DIR`. Confirm the PDF hash and reviewed checkout against `release-gate.json`. PDFs under `output/pdf/` come from the exploratory renderer and are not release artifacts.

## Are the legacy bindings verified Lean computations?

No. The legacy Python fallback bindings and admitted proofs are outside the current verified target; [the assessment](../research/assessment.md) lists the exploratory compatibility APIs and their limits.

## Does an order effect show quantum probability?

No. The operator witness includes a classical stored-bit model with disturbance that reproduces each order table. Order effects alone do not identify a physical or effective quantum substrate.

## Can survey reports alone determine a forecast?

No. Observation models of the same cohort can assign identical probabilities to every report and still predict different next-census outcomes. Any forecast built only from the reports misses at least one of them by a minimax amount; an adjudicated later fate or a design assumption such as conditional independence of the reads is needed. The worked example before the contents states this case.

## What happens when a focused study fails?

`scripts.run_rg_memory` keeps the partial products, writes `failure.json` with the failing stage, error type, message and local source hashes, and exits nonzero. The full reproduction retires any earlier success receipt before it starts and records failure explicitly.

## Where do I start reading?

The [README](../../README.md) maps the studies and links every guide; [usage guide](how-to-use.md) gives the commands.
