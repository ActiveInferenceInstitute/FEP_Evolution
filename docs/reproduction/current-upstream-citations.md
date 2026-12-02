# Current software citations and reproducible currency

Currency is recorded as an observation with a version and an exact source identity. A newer default-branch head of an upstream repository is an observation only: the pins, not the heads, identify the executed sources, so later movement of a branch cannot silently change the admitted methods. A version label alone is insufficient because a branch may contain post-release changes. The admitted commits and declared versions are generated from the pin files in [current reproduction](current-reproduction.md), and [the counts record](../counts.md) restates them.

| Resource | Citation and interpretation |
|---|---|
| GNN | [Version-specific software archive](https://doi.org/10.5281/zenodo.24167564); [concept DOI](https://doi.org/10.5281/zenodo.7803313). The archived release and the executed source commit identify separate artifacts: the pinned commit is later than the tagged release and is not byte-equal to that archive. |
| FEP_Formal | [Version-specific software archive](https://doi.org/10.5281/zenodo.23631895), with a [separate preferred article](https://doi.org/10.5281/zenodo.23607007). Actual imports, Lean version and Mathlib commit are bound independently. The formal source pin follows the published merge of the [paired-read calibration pull request](https://github.com/ActiveInferenceInstitute/fep_formal/pull/271). |
| Active Inference Ontology | [Archived content release](https://doi.org/10.5281/zenodo.7972289). The archive metadata labels its version with a year; this is not a claim of a newer content release. |
| cognitive | [Versioned repository citation](current-reproduction.md#upstream-source-identities). The inspected source provides the repository citation. |
| docxology/template | [Versioned renderer source](current-reproduction.md#upstream-source-identities). The render receipt records the imported modules and native tools. |

The exact commits used by a run remain the ones in its source manifests and execution receipts.

Official Zenodo API responses, Crossref identity records and the inspected CFF bodies are retained under the local research evidence directory with hashes. The recent biological and theoretical sources keep explicit access qualifications in the central registry. This is a targeted current-literature extension, not a systematic review or a guarantee that every newly published source has been found. The project should rerun source, model, numerical and formal checks whenever an admitted revision or dependency changes; a current citation cannot substitute for current execution evidence.

The numerical stack is credited using its maintainers’ recommended foundation articles: [NumPy](https://doi.org/10.1038/s41586-020-2649-2), [SciPy](https://doi.org/10.1038/s41592-019-0686-2) and [Matplotlib](https://doi.org/10.1109/MCSE.2007.55). These articles identify the projects; the software inventory and frozen lock record the executed releases. The [official JAX citation](https://github.com/jax-ml/jax#citing-jax) gives a software author list and repository URL, with the instruction to substitute the version actually used. It supplies no DOI. The README’s example version is not treated as current software metadata.
