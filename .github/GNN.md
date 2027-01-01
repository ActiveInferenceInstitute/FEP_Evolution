# GNN pin

FEP_Evolution reads its authored models in [`models/`](../models/) through a pinned
[Generalized Notation Notation](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation)
source. The pin is content-hash custody, not a `gnn-importer-pin/v1` file.

| Field | Value |
| --- | --- |
| Pin file | [`config/upstream_sources.json`](../config/upstream_sources.json), entry `gnn` |
| Upstream | `ActiveInferenceInstitute/Generalized_Notation_Notation` |
| Tag | `v6.0.0` |
| Revision | `fe5f9cc0d717e71e3855e0029843da4cc98ef3d4` |
| Owner hashes | per-file SHA-256 of the executed GNN sources, in the same entry |
| Conformance job | `numerical` in [`.github/workflows/ci.yml`](workflows/ci.yml) (checks GNN out at the revision into `.upstream/gnn`); the path-filtered pull-request lane in [`.github/workflows/pr-advisory.yml`](workflows/pr-advisory.yml) runs the same numerical entry point on its advisory legs; `lean-build.yml` uses the same revision |

Locally, check out GNN at the revision, then run the numerical gate with `GNN_ROOT`
pointing at it:

```bash
GNN_ROOT=<gnn-checkout> PYTHONPATH=src MPLBACKEND=Agg \
  uv run --frozen --no-sync python -m scripts.verify numerical
```

The generated pin table is in [`docs/reproduction/current-reproduction.md`](../docs/reproduction/current-reproduction.md).
