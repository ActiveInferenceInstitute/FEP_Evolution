# Implementation guidance

Read the root AGENTS.md, docs/architecture.md and docs/workflow.md before changing this
folder. The scientific source path is models/ -> admitted upstream extraction
and inference -> synthesis -> retained arrays -> figures/tables -> the native
docxology/template manuscript.

## Current numerical and formal surface

synthesis/ owns the finite evolutionary mechanisms, exact population laws,
learning and controller adapters, projected generator dynamics, analytical
checks, source admission and publication evidence. Every quantity must retain its
carrier, support, clock and independently supplied reproductive map. A Python
identity, a native Lean theorem and an empirical biological claim are different
evidence classes. Follow docs/research/assessment.md and docs/research/analytical-concordance-scope.md.

GNN extraction and inference come from the source revision admitted by the
configuration; missing or changed owners must fail. Formal extensions compose
the actual fep_formal interfaces. Do not introduce substitute inference engines
or claim a new theorem from a numerical residual.

## Exploratory compatibility APIs

fitness/, phylogenetic/, population/ and variational/ retain historical public
APIs. Their names and test coverage do not establish a biological interpretation.
Use the canonical synthesis functions when the mathematical contract agrees,
rather than maintaining duplicate normalization or accounting algorithms.
Respect existing callers, model callback semantics and random streams when
consolidating these paths. docs/development/legacy-model-selection.md records one such
consolidation; docs/research/assessment.md records the broader interpretation limits.

The canonical tests use top-level imports such as synthesis.probability through
the configured src search path. Existing consumers also import src from the
repository root. Preserve both supported layouts where the legacy API exposes
them; do not assume their exception classes are interchangeable across layouts.

## Conventions

Manuscript templates in `docs/manuscript/sections/` carry no handwritten numerals, spelled-out quantities of the classes in `synthesis/quantity_words.py`, or math. Report modules register values as `ManuscriptValue` tokens collected in `synthesis/report_variables.py`, and symbols and equations come from `synthesis/notation.py`. Arrays in the typed modules are annotated `FloatArray` and read through `.item(...)`. Tests state Given/When/Then, compare against independent hand calculations and never mock the method under test.

## Validation and source provenance

Use the documented frozen uv commands and the maintained file selections in
`scripts.verify`. Coverage must meet the configured floor. Basedpyright uses the
locked baseline described in `docs/development/type-checking.md`. A passing result means
there are no unbaselined diagnostics. Preserve the baseline and warning policy
when correcting a failing change.

source_lineage binds authored code, models, configuration, instructions, study
inputs and test fixtures. Generated .egg-info beneath src is excluded so a clean
checkout and a locally built checkout have the same scientific source inventory.
Bytecode, generated package metadata and rendered outputs are outside the release
Git tree. Keep existing local artifacts and run receipts intact when making
source changes; validate the exact final tree and record a new output run.
