# GNN sequences and generator reduction

## Complete synaptic simulation configuration and conditional estimands

\autoref{tbl:synaptic-configuration} lists every setting of the synaptic simulation and \autoref{tbl:synaptic-results} lists its computed quantities and conditional estimands.

{{paper.configuration.synaptic}}

: Runtime configuration of the synaptic simulation. {#tbl:synaptic-configuration}

{{synaptic.results}}

: Computed quantities and declared methods of the synaptic simulation, including paired endpoint effects conditional on shared latent trajectories. {#tbl:synaptic-results}

The exact hidden-phase filtering oracle enumerates short state paths independently of the GNN recursion. Parameter updates remain a filtering-based approximation. Physical contact alignment allows a global cyclic phase rotation, reflecting the arbitrary phase origin. Paired effects condition on shared latent trajectories and random streams; held-out measurements are newly sampled. Neither the score nor its uncertainty is a biological validation or an exact parameter-integrated Bayes factor.

## Complete generator reduction configuration and predictive diagnostics

\autoref{tbl:renormalization-configuration} lists every setting of the generator reduction and \autoref{tbl:renormalization-results} lists its computed diagnostics.

{{paper.configuration.renormalization}}

: Runtime configuration of the generator reduction. {#tbl:renormalization-configuration}

{{rg.results}}

: Computed quantities and predictive diagnostics of the generator reduction, with exactly lumpable, nonlumpable and Moran-binned cases reported separately. {#tbl:renormalization-results}

For arbitrary initial laws the eliminated dynamics includes a hidden-state forcing term, in addition to the memory convolution. It vanishes when the initial fine distribution equals the stationary conditional lift of its coarse distribution. Strong lumpability is tested independently of this restriction. Generator conservation, stationary agreement, nested algebraic composition, retained eigenvalues, and prediction errors are checked separately. A wrong-clock control and a nonlumpable counterexample establish that these checks can reject incorrect reductions.

## GNN source provenance, native execution, and parameter-learning boundaries

The authored GNN specification, admitted source revision, owner-file hashes, and completed posterior and action-score calls are retained with the numerical output receipt. The native inference implementation supplies the posterior conditioning; the observation adapter evaluates Gaussian densities and the orchestration controls precision adaptation and contact proposals. Parameter learning conditions on filtered residuals and therefore remains an approximation to joint latent-state and parameter inference. Generator experiments have separate source and numerical identities, and their closure diagnostics are computed from complete dynamical propagators.

## Paper-grounded renormalization and complete finite projection

The published variational synthesis separates particular grouping, temporal reduction and the conditional evolutionary interpretation [@friston2023]. \autoref{tbl:paper-object-map} identifies which of those objects the finite construction supplies. Precise published section, equation and page locators, together with fresh source hashes, appear in the accompanying primary-source ledger.

| Source object | Finite construction | Interpretation boundary |
|---|---|---|
| Grouping through sparse particular coupling | Prescribed blocks of generator states | A state partition does not identify sensory, active and internal biological entities. |
| Retained slow parameters and initial conditions | Declared aggregate, conditional lift and transformed clock | A lifted distribution is not an inferred genotype or a derived separation of biological lifetimes. |
| Phenotypic path action and evolutionary evaluation | Independent state-transition and reproductive models | The genotype-to-path likelihood condition needs its own joint process; it does not follow from generator conservation. |
| Exact coarse prediction | Intertwining under a declared initial-law class and clock | Stationary agreement or retained eigenvalues alone are insufficient. |
| Complete projected evolution | Instantaneous dynamics, memory convolution and unresolved-initial-state forcing | Conditional-lift preparation can remove forcing while leaving memory. |
| Lag composition at nested levels | Signed hidden contributions from the fine and intermediate projections | A failure at an intermediate level need not survive a coarser readout. |

: Objects of the published variational synthesis, the finite construction that supplies each, and the boundary on its interpretation. {#tbl:paper-object-map}

The finite memory and forcing terms are linear elimination identities for the supplied generator and projection. Their time-domain reconstruction and resolvent interpretation test that declared reduced process. They do not implement momentum-shell integration, infer a particular blanket or establish an evolutionary RG fixed point [@polchinski1984]. The generalized-Langevin and optimal-prediction sources distinguish unresolved dynamics from an assumed instantaneous closure [@mori1965] [@zwanzig1961] [@chorin2000].

Equation {{eqref.rg_nested_semigroup_defect}} follows by subtracting the product of the projected propagators from the projection of their fine product. The removed operator is the complement of the final projection. Add and subtract the intermediate projection to recover the signed terms. For reversible fine dynamics and equal positive lags, the stationary inverse-mass inner product makes the fine propagator self-adjoint. The nested discarded projections are orthogonal, so each term contributes a nonnegative quadratic form in the induced final inverse-mass inner product. This property uses reversibility and equality of the lags. The matrix decomposition itself applies to unequal lags and does not require reversibility.


A second comparison separates the time evolution of relative entropy from a comparison of paired representations at the same observed outcome. Equation {{eqref.rg_entropy_budget}} uses a single stationary reference and the times being compared. Equation {{eqref.rg_observation_vfe_gap}} uses a posterior reference and a single supported outcome. A recognition law at the posterior conditional lift attains equality in the latter relation. Applying a new outcome changes the posterior conditionals and the evidence, so its free-energy difference includes terms beyond the conditional projection gap.

The synaptic reconstruction has a separate relationship to the source study. Its native finite-phase GNN inference, residual-based precision approximation and contact intervention supply inspectable working components. The author software uses continuous dynamics and generalized inversion with prior-change evidence calculations [@kiebel2011] [@friston2018bmr]. Reusing the conceptual sequence of inference, adaptation and structural selection does not establish numerical equivalence to the original simulation or validate the broader fitness lemma.
