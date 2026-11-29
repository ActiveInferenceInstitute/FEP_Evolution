---
name: Bug report
about: A command, test or gate fails, or a result does not match the manuscript
title: ""
labels: bug
---

## What was run

The exact command, from the repository root, and the commit it ran on.

## Expected

What you expected, for example a passing gate or a value stated in the manuscript.

## Observed

What happened instead. Paste the first error and the relevant output, or name the failing receipt or artifact.

## Environment

- Operating system and Python version
- Output of `uv --version`
- Upstream checkouts used (`GNN_ROOT`, `FEP_FORMAL_ROOT`, `FEP_TEMPLATE_ROOT` and the others involved) and whether each was at its pinned revision
- Lean compiler version, if the formal build is involved

## Gate or test

Which gate, script or test is affected (for example `scripts.verify numerical`, a named test file, or a study producer).
