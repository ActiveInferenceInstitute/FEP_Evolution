# Security policy

This repository is research source for a monograph and its reproducible numerical studies. It publishes no service and holds no user data.

## Reporting a vulnerability

Please do not open a public issue for a vulnerability. Report it privately, either by email to <daniel@activeinference.institute> or through GitHub private vulnerability reporting on the repository's Security tab. Include the affected file or command, the steps that reproduce the problem and the impact you expect. Reports are acknowledged by email, and a fix or a decision is communicated in the same thread.

## Scope

In scope:

- Code in `src/`, `scripts/` and `repo_utilities/` that mishandles untrusted input, for example unsafe parsing of configuration, receipts or data tables, path traversal when writing outputs, or unsafe subprocess use.
- Workflows in `.github/` that expose secrets or run untrusted code with write permissions.
- Pinned dependencies in `uv.lock` with a known vulnerability that affects how this code uses them.

Out of scope:

- Scientific disagreements with the manuscript, which belong in a regular issue.
- Vulnerabilities in the upstream repositories and tools the project pins; report those to their maintainers.
- Findings that require a modified local checkout or a hostile local environment.

## Supported code

Security fixes are made on the default branch. Archived releases on Zenodo are immutable records and are not patched.
