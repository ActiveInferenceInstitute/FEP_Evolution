# Scientific development and release workflow

1. Establish the actual checkout, source pins and runtime before changing anything. Preserve unrelated local work. Parallel copies belong in separate Git worktrees.
2. Name the scientific target: an identity, conditional recovery, added process model or empirical comparison. State its carrier, support, clock, observation law and reproductive/inheritance assumptions. Choose a reference calculation or counterexample that can discriminate the intended behavior.
3. Change the smallest responsible source or configuration. Keep model arrays in authored GNN, symbols/equations in the notation registry, bibliography/access records in the reference registry and generated values out of manuscript prose. Add a meaningful regression only when a changed behavior needs one. A document never restates a count, version, pin, threshold or result: regenerate [the counts record](../counts.md) with `python -m synthesis.doc_counts` and the generated blocks with `python -m synthesis.doc_tables`, and point to them from prose.
4. Run focused checks first. Source admission, native GNN execution, numerical recovery and Lean admission answer different questions. Run the real relevant interface; a source inspection or a historical receipt does not replace execution.
5. Run `python -m scripts.verify release` from the frozen environment and exact candidate checkout. Set `FEP_OUTPUT_DIR` to a new retained path. The gate runs the offline lock and quality checks, then full reproduction with tests and coverage, native GNN, numerical controls, the atlas, fresh Lean compilation and actual template rendering. Receipt and manuscript validation are part of reproduction.
6. Review the actual PDF and exported figures. Check physical graphical-abstract destinations, equations, bibliography, tables, labels and scientific scope. Bind visual acceptance to the actual PDF/image hashes; changed pages require renewed inspection or a documented byte-identical transfer.
7. Verify the clean committed candidate's `release-gate.json`, reproduction receipt, PDF hash and the recorded run receipts. Treat dirty-worktree runs as development evidence. Check the live PR head and base at publication. After merge, follow the integration and closeout checks below. Publication is a separate step and preserves prior artifacts and local work.

The canonical command payloads and required environment bindings are in [usage guide](../guides/how-to-use.md) and [the reproduction guide](../reproduction/current-reproduction.md). GitHub Actions can be dispatched, or run the path-filtered pull-request numerical advisory lane, for additional hosted evidence. A hosted status is independent of the local release gate.

Keep evidence at its actual level. A compiled finite proposition does not validate a biological identification; a synthetic held-out score is not an empirical fit, and a behavioral held-out score on measured foraging records says nothing about inheritance, reproduction or fitness; an exact law identifies the supplied process, not the adequacy of that process for an organism. [The analytical scope guide](../research/analytical-concordance-scope.md) and [formal guide](../../formal/README.md) state those boundaries.

## Integration and closeout

Compare the exact merged default-branch tree with the tree in the clean candidate gate. Run the full offline gate again when those trees differ. With an identical tree, use a fresh smoke on the integrated commit that verifies the retained receipt, manuscript reconstruction, and PDF hash against the canonical checkout. Retain the exact commits, ordered merge parents, checkout readback, and successful smoke record.

Copy the visually reviewed PDF from the admitted retained run. Rehash the destination against the verified PDF and record its path in the delivery receipt. Keep the full gate, reproduction, visual review, integrated-main smoke, publication readbacks, and delivery together in durable evidence before scratch cleanup.

Before retiring a reviewed worktree, verify its branch and reflog ancestry, local changes, ignored files, locks, and active handles. Archive the exact eligible worktree through the host’s reviewed recovery route. Verify the archive and registration before pruning reviewed merged refs with non-force deletion. Keep the plan, application receipt, and final ref readback with the closeout.

## Read-only artifact checks

The read-only checks inspect different contracts.

```sh
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.check_receipt
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.check_manuscript
```

The receipt check rejects source drift and altered or missing artifacts. The manuscript check reconstructs the ordered templates, citations, registry values and token uses. Neither alone recomputes every numerical result. Source changes invalidate a previous current-source receipt, including changes to source-bound documentation.
