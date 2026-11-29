# Distributed SPM synaptic reference

`DEM_Dendrites.mat` is unchanged numerical reference data from the SPM project,
commit `8bad2aac8c35b42cc6ea913250953928461a8a99`:

https://github.com/spm/spm/blob/8bad2aac8c35b42cc6ea913250953928461a8a99/toolbox/DEM/DEM_Dendrites.mat

The source SHA256 is
`b3a2d0b0e402a0fc528cf540e7aa0fdeed0204f7d9e7d8bf33ea6222e242bf6b`.
SPM's GPL version 2 or later license is retained in `SPM-LICENCE.md`; this
third-party asset is separate from this repository's own source license.
No SPM MATLAB code is vendored into the executable Python methods.

Only G (physical contacts), H (conditional log precisions), F (the saved DEM
free-energy history), and N (sample count) are loaded. The saved data uses 128
samples and a final-minus-initial F of approximately 7530.53, whereas the paper's
caption describes 120 time units and its displayed curve differs. Replotting
this distributed example is therefore a version-qualified reference, not an
assertion of exact reproduction of the 2023 published trace or a fresh DEM run.
The new GNN finite-state reconstruction has a different generative model and
reports conditional predictive log likelihood, not DEM variational free energy.
