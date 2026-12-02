# Variational synthesis: source and executable reproduction map

This map separates published constructions, reference software and proposed independent implementations. It does **not** certify execution of SPM or numerical reproduction of the original 2023 run.

The unchanged official publisher PDF (its `SHA256` is in the [portable provenance record](../rg-source-provenance.json)) carries the figures of the article, including Figure 4 on a printed page that the provenance record locates; page-image inspection and the EuropePMC article XML agree. The author's PDF is an alternative source, and the publisher page is the preferred Figure 4 locator. Source custody (publisher PDF and XML, selected page images, the official Nobel lecture and immutable SPM text copies) is recorded in the [primary-source ledger](../research/scholarship/rg-primary-source-ledger.md) and its [portable provenance record](../rg-source-provenance.json). Saved MATLAB workspaces and scripts are not part of the repository, so claims below about them describe inspected reference material, not retained custody.

## Source identity and scope

The target is Friston et al., *A Variational Synthesis of Evolutionary and Developmental Dynamics*, Entropy **25**(7), 964, DOI [10.3390/e25070964](https://doi.org/10.3390/e25070964). The [published PMC record](https://pmc.ncbi.nlm.nih.gov/articles/PMC10378262/) identifies the authors; fresh [EuropePMC article XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10378262/fullTextXML) confirms the figures. The review compared the PDF copies below:

| Source artifact | Observed identity | Reproduction consequence |
|---|---|---|
| `entropy-25-00964-v2.pdf` from [publisher asset](https://mdpi-res.com/d_attachment/entropy/entropy-25-00964/article_deploy/entropy-25-00964-v2.pdf?version=1687741685) | All figures; `SHA256` and Figure 4 locator in the provenance record | Publisher bytes and selected page images inspected; text extraction includes hidden/duplicated proof material, so actual page images govern figure and equation locations. |
| `author-published.pdf` from [Chris Fields](https://www.chrisfieldsresearch.com/variational-synthesis-pub-2023.pdf) | All figures; `SHA256` in the source manifest | Alternative copy: Figure 4 appears on a different page than in the official publisher PDF, which carries the same schematic. The author-copy font encoding is damaged. |
| `pmc-published.html` and `pmc-published-clean.txt` | Published full text, mathematical markup and references | Main equation and caption reference; it is not a substitute for original numerical data. |

The publication is under the `CC-BY-4.0` license, as confirmed in the publisher PDF and EuropePMC XML. Source images remain attributed to the authors. The paper's linked [supplementary glossary](https://www.activeinference.org/research/resources/variational-evolution) could not be retrieved. It is a glossary link, not a verified simulation archive. The paper's general data-availability statement does not supply a seed, exact software revision, original figure arrays or run receipt.

## Figures and concrete implementation targets

| Figure and visually inspected artifact | Published construction | Executable target and required observation |
|---|---|---|
| Figure 1, `figure1-page06.png` | Sparse influence diagrams at phenotypic and genotypic scales; external, sensory, active and internal states; bottom-up reduction/grouping and top-down parameters. | Store the actual dependency graph. Reject an external-to-internal or internal-to-external edge outside the permitted dependency structure. Plot observed graph structure, not only a decorative blanket. |
| Figure 2, `figure2-page09.png` | Recursive nested particles; slow reduction followed by coupling-based grouping into next-scale sensory and autonomous subsets. | Save each scale's partition, reduction map, retained parameters, discarded coordinates and interparticle dependencies. Test composition across several reductions and a deliberately invalid grouping. |
| Figure 3, `figure3-page16.png` | A: neuronal illustration. B: contacts grouped by input class, with ideal block connectivity. C: precision history, evidence history, connectivity at selected cycles. | Produce genuine model observations, posterior histories and evidence values. Retain every cycle, the connectivity matrices and the random seed. Preserve nonmonotonic iterations. Figure A is explanatory artwork, not a measured output of this simulation. |
| Figure 4, official publisher p. 17; author p. 19 is the alternative copy | Generative model/genotype → development and behavior → entity/phenotype → model selection and renormalization → genotype. | Link actual before/after model parameters to a lifetime receipt and the resulting selection update. This diagram alone demonstrates neither causal sufficiency nor a renormalization calculation. |

The Figure 3 caption states the generations, the arbitrary time units per lifetime and the detectable waves. Those are caption targets, not verified parameters of the current distributed MATLAB demonstration. Its panel label says log-precision; the available SPM demo plots `exp(H)`, so a faithful new figure must label its chosen quantity explicitly. The displayed evidence curve is not monotonically increasing at every generation. [Published source](https://pmc.ncbi.nlm.nih.gov/articles/PMC10378262/)

## Equation-to-implementation contract

| Paper location | Mathematical object | Minimum check that can fail |
|---|---|---|
| Equations (1)–(2), Section 2.1 | Stochastic dynamics of `x=(eta,s,a,mu)`, sparse drift and a steady-state potential/solenoidal decomposition. | Check actual Jacobian dependencies; if claiming a stationary density, verify normalization and stationarity independently. A graph alone does not prove conditional independence or the decomposition. |
| Equations (3)–(6), Section 2.2 | Path action, generalized coordinates and least-action dynamics. | For a declared finite path model, sum negative log path probabilities and compare with independent enumeration. Label a finite discrete path score as a discretization/analogue, not the original continuous Onsager–Machlup construction. |
| Equations (7)–(8), Section 2.3 | `G` partitions states into particles with sensory and autonomous dependencies. | For every proposed particle, validate dependencies against the actual transition/drift model. Reject an added forbidden edge. Grouping by equal phenotype labels is insufficient. |
| Equations (9)–(10), Section 2.3 | Alternation of `G` and `R`; `R` retains invariant or slow initial states and flow parameters. | Export explicit reduction and grouping operators at each level; test slow-variable retention and closure. Bare projection onto slow eigenvectors omits the paper's individuation by grouping. |
| Equation (11), Lemma 1 | Conditional genotype surprisal is identified with phenotypic path action. | Treat the identity as an assumption or a separately checked property of a fully specified joint model. Report a residual on an exact finite witness and include a counterexample where an independently chosen evolutionary kernel violates it. |
| Equations (12)–(15) | Coupled fast and slow gradients; the fast description invokes small fluctuations, while the slow flow includes drift and solenoidal structure. | Test gradients against finite differences and preserve stochastic variation. A monotonic mean score does not verify the stated stochastic mechanics or all solenoidal terms. |
| Equations (16)–(18), Lemma 2 | Variational free energy equals posterior divergence minus log evidence; gradients yield generalized filtering under the stated assumptions. | Enumerate a small exact posterior; test `F + log p(o) = KL(q || p(s|o)) >= 0`, equality at the exact posterior and strict inequality for a mismatched posterior. Reject zero-support contradictions explicitly. |

These are proposed executable acceptance checks, not claims that this research task ran them. The paper's Section 6 explicitly leaves the conditions for its fitness lemma open. A finite simulation cannot certify that identity for all biological systems. [Published equations and limitations](https://pmc.ncbi.nlm.nih.gov/articles/PMC10378262/)

## What counts as real RG in the finite extension

The paper's operator is a particular construction: extract slow parameter/initial-state information and regroup according to sparse coupling. Classical RG also requires transformed effective descriptions and scale dependence; Wilson's [official Nobel lecture](https://www.nobelprize.org/uploads/2018/06/wilson-lecture-2.pdf), especially printed pages 104 and 111–112, explains repeated elimination of fluctuations, rescaling and fixed-point analysis. It does not identify every aggregation or moving average with RG.

A defensible **independent finite CTMC extension** can use an explicitly stated row-generator convention. Let `Q` have nonnegative off-diagonal entries and zero row sums, and let `C` be the binary microstate-to-block indicator (`n × m`). Strong lumpability means that, for microstates sharing a block, their total rates into each other block agree. Then there is a generator `Qbar` with

```text
Q C = C Qbar
exp(t Q) C = C exp(t Qbar).
```

After explicitly choosing positive time scaling `a`, define `Q_next = a Qbar`. Compare coarse evolution at rescaled time `t/a` against fine evolution at `t`. For successive maps `C1,C2`, check the direct map `C1 C2`, effective generator composition and product of time scalings. With a declared lifting `L` satisfying `L C=I`, `L Q C` is a candidate coarse generator; it is exact only when the closure relation holds. A stationary-weighted average is not automatically exact.

This finite formulation is independently derived from the block-rate condition; [Kemeny and Snell, Section 6.3, Theorem 6.3.2](https://math.pku.edu.cn/teachers/yaoy/Fall2011/Kemeny-Snell_Chapter6.3-4.pdf) supplies the corresponding discrete-chain lumpability criterion. The [publisher's book record](https://link.springer.com/book/9780387901923) identifies the 1976 edition and original 1960 publication. Applying the criterion to a uniformized finite generator supplies the CTMC construction. The chapter extract is retained for inspection; it is not asserted to be freely redistributable.

Required numerical controls for a successive-reduction demonstration:

1. Verify `Q C − C Qbar` is numerically zero and compare independently computed matrix exponentials at multiple times and microstate initial conditions.
2. Perturb one within-block state's exit rate; require closure to fail and report the actual residual. Do not silently publish the averaged process as exact.
3. Verify probability conservation, positivity, stationary-distribution pushforward and the spectral inclusion expected under exact closure. Retained modes are not necessarily the slowest; measure their rates.
4. Record time-rescaling factors, generator parameters and dimension at each scale. A flow of successive steps without a demonstrated fixed point supplies no critical exponent or universality claim.
5. Keep a non-lumpable biological/evolutionary kernel as a failure example. Do not redefine its partition or tolerance after seeing the result merely to obtain a pass.

This is genuine generator coarse-graining with explicit closure and scale transformation. It remains a finite extension, **not** a complete implementation of the 2023 paper's continuous path-space reduction, emergent blankets, recurrence or evolutionary fitness lemma. In particular, a block indicator does not by itself establish the paper's sensory/autonomous partition.

## Available synaptic software and exact parameters

The paper's text cites Kiebel and Friston (2011) for the generative model; its Figure 3 caption instead points to Friston, Parr and Zeidman (2018) on BMR. The [publisher full text of the former](https://www.frontiersin.org/journals/systems-neuroscience/articles/10.3389/fnsys.2011.00080/full) explicitly names `DEM_demo` → **Synaptic selection** in the SPM DEM toolbox. It supplies a continuous model, generalized filtering, precision learning and model search on separate timescales.

The reference software is official `spm/spm` at the commit pinned in the table below (its commit metadata date is in the source manifest). This is an immutable comparison pin, not a demonstrated release pin of the paper or a claim about the latest SPM release. The demo, Lotka–Volterra helper, log-evidence helper and GPL licence were read at this pin; the saved MATLAB workspace was inspected only for array shapes:

- `DEM_demo_dendrite.m`: simulation entry point.
- `spm_lotka_volterra.m`: latent continuous dynamics.
- `spm_log_evidence.m`: Gaussian prior-change evidence calculation.
- `DEM_Dendrites.mat`: distributed saved workspace, loaded with SciPy solely to inspect real arrays.
- `README` and `LICENCE`: the GNU General Public License at the version the file states. The retained source and data are external reference artifacts, not relicensed project implementation. A source port must respect those terms; independently written equations must still be attributed.

The pin and its reference files:

<!-- generated:spm-sources -->
| Pin or file | Role |
|---|---|
| `8bad2aac8c35b42cc6ea913250953928461a8a99` | Pinned `spm/spm` commit |
| [`LICENCE`](https://github.com/spm/spm/blob/8bad2aac8c35b42cc6ea913250953928461a8a99/LICENCE) | Reference file |
| [`spm_log_evidence.m`](https://github.com/spm/spm/blob/8bad2aac8c35b42cc6ea913250953928461a8a99/spm_log_evidence.m) | Reference file |
| [`spm_lotka_volterra.m`](https://github.com/spm/spm/blob/8bad2aac8c35b42cc6ea913250953928461a8a99/spm_lotka_volterra.m) | Reference file |
| [`toolbox/DEM/DEM_Dendrites.mat`](https://github.com/spm/spm/blob/8bad2aac8c35b42cc6ea913250953928461a8a99/toolbox/DEM/DEM_Dendrites.mat) | Reference file |
| [`toolbox/DEM/DEM_demo_dendrite.m`](https://github.com/spm/spm/blob/8bad2aac8c35b42cc6ea913250953928461a8a99/toolbox/DEM/DEM_demo_dendrite.m) | Reference file |
<!-- /generated:spm-sources -->

| Parameter or step | Observed source value/operation |
|---|---|
| Random initialization | `rng('default')`; contacts initialized from a permuted balanced list of input classes. The demo supplies no explicit cross-language RNG equivalence. |
| State/input counts | `np=5`, `ns=4`, `ny=np*ns=20`; `w=kron(1:5,ones(1,4))`. The `ns` comment says dendritic segments although the paper describes segments with contacts; preserve this naming discrepancy. |
| Dynamics | `dx=P sigmoid(x) − x/8 + 1`; cyclic antisymmetric nearest-neighbor matrix scaled by `exp(v)`, plus `I−ones`. Model initial state is `[-4,-5,-5,-5,-5]`. |
| Observation | Select latent coordinates using contact indices. Gaussian observation noise is generated by SPM, not categorical emission sampling. |
| Priors | Log-precision mean `−2`, covariance `2`; latent/process precision `exp(16)` and second-level cause precision `exp(16)`. |
| Input and inversion | `N=128`, constant cause `U=log(1/2)`, `E.nE=4`, `E.s=1`; `spm_DEM_generate(M,U,Q,{2 16},{8})`, then `spm_DEM` for each cycle. |
| Model comparison | For synapse `k`, set alternative prior mean `rE(k)=4`, keep its prior covariance unchanged, and evaluate the alternative-versus-baseline log evidence `Z(k)`. |
| Relocation | Relocate contacts for which `Z<0`; draw another balanced random contact list and replace only selected contacts. The resulting partial replacement need not retain balanced counts. Regenerate observations. |
| Recorded arrays | Record contacts `G(:,i)`, `DEM.F(end)` as `F(i)`, and posterior log-precision `H(:,i)` before relocating, for every cycle. |
| Plots | Evidence offset `F−F(1)`; precision `exp(H)`; contact weights `exp(H)` at cycles `[1,2,32,48]`. |

In the earlier article, the low and high log-precision priors and the comparison threshold are those of its Methods. A negative BMR result favors the low-gain baseline. Do not implement “remove any synapse whose removal increases variational free energy”: that has the wrong direction for evidence improvement. The paper's body and caption wording differ, so the operative sign should be specified through the actual evidence ratio. The [BMR preprint](https://arxiv.org/abs/1805.07092) uses **ELBO** sign for its free energy, opposite to the divergence-minus-log-evidence VFE convention used here. Its prior-change identity requires the same likelihood; changing the emissions and rerunning inference is model comparison but not automatically analytic BMR.

The earlier article's methods and the paper's caption specify different time discretizations and repeated trials. They cannot be silently equated. The earlier model admits cyclically shifted solutions, so final connectivity should be scored against the best permitted cyclic alignment rather than only an identity matrix.

### Saved-data inspection does not identify the original figure trace

Loading `DEM_Dendrites.mat` with `scipy.io.loadmat(..., simplify_cells=True)` reports the shapes of `G`, `H` and `F`, and the time-bin count `N`, which the source manifest records. The stored evidence gain relative to the first cycle differs from the gain that the paper's Figure 3 trace visually ends near. Therefore, the saved workspace may be plotted as a **distributed SPM reference run**, but it is not established as the numerical data behind the paper's figure. Reading/replotting these arrays is artifact recapitulation, not fresh execution of the continuous inference algorithm.

## Independent GNN reconstruction and improvements

Use Generalized Notation Notation as an executable generative-model specification with explicit state, observation, action, prior, transition and policy dimensions. The implemented reconstruction uses a latent-phase model with a hidden state for each pool and a Gaussian observation channel for each contact (the layout of `models/synaptic_sequence.md`), passing likelihood-conditioned finite-state inference through the native GNN posterior entry point. This makes sequence inference, learned precision and slower contact search inspectable. It is a **finite GNN reconstruction inspired by the paper**: discrete-state filtering with Gaussian emissions is not SPM generalized filtering, and its approximate precision update is not the original Gaussian parameter inversion.

Useful acceptance scenarios for that implementation:

- Compare the finite model's sequential log evidence and posterior against full enumeration for a short sequence; use mismatched observations and transition order as negative controls.
- Run fast inference, reliability learning and slow contact search separately, recording which stage changed each quantity. Preserve the stage boundaries in receipts.
- Compare learned selection against no-selection and shuffled-sequence controls across predeclared independent seeds. Shared latent waves and noise pair the complete physical-contact interventions; the arms' observations differ because physical contacts are the intervention. Frozen-parameter, independently noisy held-out observations distinguish evaluation from training. This is not a fixed-dataset comparison of inference algorithms.
- Retain all contacts, posterior probabilities, evidence terms, random proposals and acceptance decisions. Score cyclic sequence alignment and held-out predictive evidence; do not enforce a positive training trajectory by replacing failing seeds.
- Explicitly record omitted continuous generalized coordinates, Gaussian covariance updates, SPM solenoidal dynamics and the original RNG. Do not infer numerical equivalence from similar-looking plots.

GNN syntax validation, mathematical model checks, runtime execution and visual figure inspection are separate evidence layers. A valid document does not establish correct inference; a successful finite reconstruction does not establish the paper's general evolutionary claims.

## Verification scope and remaining limits

The source inspection covered nonempty source artifacts, PDF and PNG signatures, source `SHA256` values, source-code parameters, readable MATLAB shapes, registry parsing and the presence of every figure target. Retained artifact hashes and URLs, including failed retrieval observations, are in the source manifest named by the ledger. Neither source inspection runs the prospective numerical acceptance scenarios above. No MATLAB/SPM execution, original figure-data equivalence, original random-seed recovery, universal RG fixed point, biological validation or complete reproduction is claimed. The reference keys that carry this material are `friston2023`, `kiebel2011`, `friston2018bmr` and `wilson1983`; Kemeny–Snell is cited directly without inventing a DOI to satisfy the registry schema.
