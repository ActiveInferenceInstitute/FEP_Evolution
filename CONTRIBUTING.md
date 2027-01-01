# Contributing

Install and run with the locked uv commands and the environment bindings in the [README](README.md#install-and-reproduce); [AGENTS.md](AGENTS.md) lists the layout and the standing commands. Preserve unrelated dirty work and all failed evidence. Participation follows the [code of conduct](CODE_OF_CONDUCT.md); report vulnerabilities as described in the [security policy](SECURITY.md).

Reproduce a defect before fixing it. Use real files, local processes, analytic examples, and fixed random streams; do not use mocking frameworks. A passing gate must reject an intentionally invalid input. Never suppress a generator, renderer, or test failure.

Run the [local release gate](docs/guides/how-to-use.md#verify-a-release-candidate) against the exact candidate checkout in a fresh retained output directory. It covers the offline lock check, Ruff lint and format, the locked type baseline ([type checking](docs/development/type-checking.md)), tests with at least 90% source coverage, real GNN integration, strict native Lean compilation and complete manuscript reproduction. Review the rendered PDF and retain the gate and host receipts before the separate [publication steps](docs/development/workflow.md). The numerical mode is available for focused work. Manually dispatched GitHub workflows, and the path-filtered pull-request numerical advisory lane, provide optional hosted evidence.

Scientific claims must state their carrier, support, observation, inheritance, and reproduction assumptions. Numerical agreement does not prove a biological interpretation. Reference exact Lean theorem statements and hypotheses. New manuscript results must be generated from retained artifacts and visually inspected after rendering.

Do not change upstream source pins to conceal drift or silently replace a missing dependency. Coordinate source updates and repeat all relevant evidence. Publication steps and repository-visibility changes need the maintainer's explicit approval.

Use the [manuscript authoring guide](docs/manuscript/manuscript-authoring.md) for registered equations, citations, figures, and tables. Manuscript templates carry no handwritten numerals, spelled-out decimals, percentages, tens, hundreds, ratios, fractions, halves, counts from three to ten, or `one` and `two` before a plural noun (`src/synthesis/quantity_words.py`; a count is a registry token or the sentence is reworded), number-form glyphs, digits attached to letters or math: every number is a registry token and every symbol or equation comes from `src/synthesis/notation.py`. Every reference in `config/references.json` must be cited. Review the caption, number, and link target in the compiled manuscript.

Documentation describes the present state in the present tense. Keep dated logs, session narration and change histories out of the guides; the [documentation contracts](docs/development/release-documentation-audit.md) list what each guide must stay true to.
