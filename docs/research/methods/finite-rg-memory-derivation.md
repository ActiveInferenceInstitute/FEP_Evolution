# Finite generator renormalization and complete projection memory

This note derives the finite-state identities used in the RG Methods and Results. They are analytical consequences of a declared continuous-time Markov model. The finite matrix rewrites and the analytic hypotheses underlying continuous propagation have separate scopes. Numerical residuals test implementations of the identities on finite examples; they do not prove the full path-space construction of Friston and colleagues.

## Conventions and assumptions

The fine state space is finite. The generator uses the **column-law** convention: off-diagonal entries are nonnegative and every column sums to zero. A strictly positive stationary probability vector is supplied. A deterministic partition has nonempty disjoint groups, and its aggregation matrix sends each fine atom to its unique group. The stationary conditional lift has a normalized conditional distribution in each column. The time dilation is strictly positive. All retained derivatives, blocks and memory expressions use the coarse clock; the fine law is evaluated at its corresponding physical time.

{{eq.generator_rg}}

The aggregation has shape retained-by-fine and the lift has shape fine-by-retained. The retained generator is square on the coarse carrier. The historical source map in docs/reproduction/variational-synthesis-reproduction-map.md sometimes uses the row-law convention; transposing its generator and aggregation statements gives the present convention. Mixing the conventions without transposes changes the intertwining condition.

## Validity of the reduced generator

**Lift normalization.** Each positive coarse stationary mass is the sum of the fine stationary masses in its group. Dividing those masses by their group sum gives a nonnegative normalized lift column. Applying aggregation to that column returns its group atom, so the matrix product of aggregation and lift displayed in Equation {{eqref.generator_rg}} is the identity on the retained carrier.

**Generator validity.** An off-diagonal retained rate is a stationary-conditional weighted sum of fine rates from a group to a disjoint group, multiplied by the positive time dilation. Every contributing fine rate is off-diagonal and nonnegative. Summing a retained generator column first over target groups recovers the zero column sum of the fine generator. Thus the transformed matrix is conservative and has nonnegative off-diagonal entries. No closure assumption is needed for this validity claim.

**Stationarity.** Lifting the aggregated stationary law recovers the fine stationary law. Applying the fine generator gives zero; applying aggregation and time dilation therefore gives zero. The pushed-forward stationary law is consequently stationary for the reduced generator. Agreement of stationary laws gives no claim about transient closure.

## Composition and clock recovery

{{eq.rg_hierarchy}}

**Map composition.** Substitute the first generator reduction into the second and reassociate the finite matrix products. The products of aggregation maps, lifts and time dilations give the direct reduction displayed above. This is an algebraic identity before any lumpability assumption.

**Nested conditional lifts.** The first lift divides fine stationary masses by the first coarse stationary masses. The next lift divides those first coarse masses by the second coarse masses. Summing over the unique intermediate group cancels the intermediate denominator and yields the fine conditional mass within the final group. Thus the composed lift equals the direct stationary conditional lift for nested deterministic partitions. This assertion depends on the shared stationary law and nesting; it is not a claim about arbitrary independently chosen lifts.

**Predictive composition.** Multiply the second intertwining identity on its right by the first aggregation and use the first intertwining identity to move the fine generator through that aggregation. The product of the time dilations then gives the final displayed identity. Induction extends this statement to a compatible finite hierarchy. Induction on powers of the generator and convergence of the finite matrix-exponential series turn each intertwining identity into an equality of propagators for every fine initial law. Coarse time at the final stage is physical time divided by the product dilation.

This construction supplies a scale-indexed map of generators. Exact composition by itself does not establish a renormalization fixed point, critical scaling or universality.

## Semigroup failure over consecutive lags at nested levels

{{eq.rg_nested_semigroup_defect}}

Write $C=C_2 C_1$, $L=L_1L_2$, and $U(u)=\exp(u a_2a_1Q)$ for the
fine propagator evaluated in final-clock units. The retained kernel
$K_2(u)=CU(u)L$ starts from a lifted final law. With the rightmost
operator applied first, the defect factors as

$$K_2(u+v)-K_2(u)K_2(v)
=CU(u)(I-LC)U(v)L.$$

The matrix $P_1=L_1C_1$ projects onto the first retained range in fine
coordinates. The final lift defines $P_2=LC$. These are projections
and $P_1P_2=P_2P_1=P_2$ follows from $C_iL_i=I$. Insert
$I-P_2=(I-P_1)+(P_1-P_2)$ to get the signed contributions. The
second term also equals

$$C_2 K_1(a_2 u)(I-L_2C_2)K_1(a_2 v)L_2,
\qquad K_1(w)=C_1\exp(wa_1Q)L_1.$$

This expression retains the exact first projected kernel. An exponential of
the first reduced generator is justified by first-level predictive closure
for the relevant lift class. If first-level strong lumpability holds, the
fine complement cannot contribute. If direct final strong lumpability
holds, $CU(u)$ factors through $C$, and $C(I-P_1)$ and
$C(P_1-P_2)$ vanish. The contributions then vanish separately even
when the first generator's block rates fail to close.

Each term has zero column mass. The maximum column total-variation norm of
a term measures the largest signed prediction change over final initial
laws, since every initial law is a convex combination of final basis laws.
Its magnitude is a bound for that term, and the triangle inequality bounds
the direct defect by the sum of term norms. The norms need not add exactly.

For the stationary conditional lifts, the discarded projections are
orthogonal in the inverse-stationary-mass inner product. If $Q$ is reversible
and $u=v$, then $U(u)$ is self-adjoint in this metric. In the corresponding
final inner product, $C$ is the adjoint of $L$, so each term's quadratic
form on a final law perturbation equals the squared norm of its projected
$U(u)L$ image. Positivity of those quadratic forms does not make their TV
norms additive and need not hold for unequal lags or nonreversible dynamics.

The producer retains the full signed matrices and the generator
intertwining residuals. The receipt validator regenerates these bounded
operators from the configuration and checks the matrix identity separately
from its plotted norms. Exact final closure and intermediate failure
coexist in the cube control where only the middle coordinate's flip rate
depends on the fastest coordinate. For the nested Moran example, each
threshold interval gets a count-based refinement with no change to the fine
birth–death mechanism.

## Projection and exact elimination

{{eq.rg_projected_blocks}}

The projection is lift followed by aggregation. Its square equals itself because aggregation followed by lift is the retained identity. The complementary projection is also idempotent; aggregation annihilates it and it annihilates the lift. Every fine vector decomposes uniquely into the lifted retained part and a complementary part. The complementary component is generally signed.

Multiplying the fine evolution by aggregation gives the upper block equation. Multiplying it by the complementary projection gives the lower block equation. Inserting the fine-vector decomposition into each derivative yields precisely the displayed blocks. The redundant fine-dimensional representation of the unresolved subspace is harmless: only its range is reached by the unresolved component and the lower coupling.

{{eq.rg_full_memory}}

Apply variation of constants to the lower block equation and substitute its solution into the upper equation. The homogeneous unresolved solution produces the initial-state forcing. The driven unresolved solution produces the convolution. This establishes the complete equation for every fine initial law, including laws outside the range of the lift.

The existing kernel in Equation {{eqref.rg_memory}} is equivalent. On the range of the complementary projection, the product of that projection with the scaled generator and its sandwich compression have the same action. Their exponential actions agree there by the power series. The input coupling lies in that range, and the output can therefore be preceded by the complementary projection without changing the kernel. The block expression is consequently the same retained memory kernel.

A lifted initial law eliminates the forcing. It does not in general eliminate the memory kernel. A retained initial law may be far from its stationary law while still having zero unresolved component. Conversely, a pure fine initial law within a nontrivial group typically has a nonzero unresolved component. Stationarity and membership in the lifted subspace are separate properties.

## Strong closure versus invariant lifted states

{{eq.rg_closure_classes}}

**All-law closure.** Decompose the identity into the projections on the right of aggregation times the scaled generator. The lifted component gives the retained block times aggregation; the complementary component gives the output coupling. Therefore the all-law intertwining identity is equivalent to zero output coupling. That vanishing removes memory and initial forcing for every initial law. Conversely, if the aggregated semigroup agrees with the reduced semigroup for every initial law on a time interval beginning at zero, differentiate at zero to recover the intertwining condition.

**Invariant lift.** Decompose the identity into the projections on the left of the scaled generator times the lift. Its retained part is lift times the retained generator; its complementary part is the input coupling. Thus invariance of the lifted subspace is equivalent to zero input coupling. It removes the memory kernel and makes every lifted law evolve autonomously, but leaves the output coupling unrestricted. An off-lift initial law can still force the retained trajectory.

Zero kernel can also occur by cancellation without either coupling being zero. It therefore cannot serve as an equivalence test for strong closure. These distinctions explain why a projected semigroup check over lifted initial laws and a worst-case propagation check over pure fine initial laws answer different questions.

## Resolvents and the domain of the inverse

{{eq.rg_resolvent_transfer}}

Take the Laplace transform of the block equations. Solve the unresolved equation for its transform, substitute it into the retained equation, and collect the retained transform. The resulting Schur complement gives the memory-dependent retained response. A lifted initial law gives the direct retained-to-retained fine resolvent; an arbitrary initial law adds the unresolved transfer term shown above.

For a general projection these identities require existence of the displayed inverses. The present stationary conditional partition supplies a stronger guarantee. Equip fine vectors with the inner product weighted by the inverse stationary masses. Conditional averaging is an orthogonal projection in this metric. The fine generator and its unresolved compression are dissipative in it, without requiring detailed balance.

To see the fine dissipativity, write a vector as stationary mass times a real component ratio. Its quadratic form is minus \(\tfrac12\) times the sum over directed edges of the nonnegative stationary edge flux multiplied by the squared difference of those component ratios. To expand that expression, include the zero diagonal differences. The squared terms then sum to zero by stationarity and zero column sums, while the cross term recovers the generator quadratic form. For a complex vector take the real part and squared moduli. Orthogonality of the complementary projection then transfers dissipativity to its compression of the scaled generator. The spectra lie in the closed left side of the complex plane. A strictly positive real Laplace rate therefore lies in the resolvent sets. The Schur complement is invertible there because the full resolvent is invertible and the unresolved block has already been inverted.

The unresolved compression has zero action on the complementary resolved range in its redundant representation, so it need not be irreducible, conservative or a Markov generator. That zero action does not obstruct inversion at a positive Laplace rate.

## Exact initial-slip counterexample

{{eq.rg_initial_slip_counterexample}}

Use the paired partition, uniform stationary law and its conditional lift specified in the Results. The unperturbed complete-graph generator has the common relaxation rate on every zero-sum vector. The perturbation's left and right vectors have zero sum, its left vector lies in the lifted range and its right vector lies in the unresolved range. The right vector is orthogonal to the constant vector and to the left vector. Consequently the perturbation preserves row and column sums, has square zero, and commutes with the unperturbed generator. The stated perturbation range leaves every off-diagonal rate positive.

The input coupling vanishes, whereas the output coupling does not. On the unresolved range the compressed generator is the scalar negative relaxation rate. For the pure first-atom initial law the unresolved component is the right perturbation vector scaled by \(\tfrac12\). Substitution in the forcing formula gives the stated exponential forcing. Integrating that forcing against the retained propagator produces the extra coarse-law term proportional to coarse time times the same exponential. Its retained components have equal and opposite magnitude, so total variation is their common magnitude. This proves the positive discrepancy while the lifted memory kernel and lifted semigroup defect are identically zero.

The configured numerical study selects an admissible perturbation strength; the registered identity states the full symbolic family. No empirical parameter is inferred in this example.

## Stationary conditional relative entropy and fixed-observation VFE

{{eq.rg_entropy_chain}}

For a deterministic partition, let $p_i$ and $\pi_i$ denote fine masses
and let $r_b$ and $s_b$ be their aggregate masses. On each block $b$
with $r_b>0$, write $p_i/\pi_i=(r_b/s_b)\{p(i|b)/\pi(i|b)\}$.
Averaging its logarithm under $p$ gives the marginal divergence plus
the weighted sum of conditional divergences. The latter is
$D(p\|LCp)$. Zero-mass blocks contribute zero with no need to assign
them a conditional fine law. Positive stationary mass ensures every
visited block and fine atom in the support of $p$ is dominated.
At fixed $r$ the lift $Lr$ is the unique minimizer of $D(p\|\pi)$,
including when $r$ has empty blocks.

{{eq.rg_entropy_budget}}

For any ordered fine states linked by a stochastic matrix
preserving $\pi$, data processing makes the fine divergence difference
nonnegative in the direction of contraction. The visible gain equals
hidden loss minus that contraction. Strong lumpability supplies
stochastic transitions on the visible carrier from *any* preparation.
When an interval starts on the stationary conditional lift, the hidden
loss upper bound is nonpositive, although later intervals need not
start on the lift.

{{eq.rg_stationary_visible_slip}}

The witness uses the supplied nonreversible perturbation of rank one.
Its reference remains uniform. The chosen fine law is strictly
positive and differs from that reference entirely within the first
block. The perturbation matrix, of unit rank, sends the perturbation to a nonzero resolved
direction. It has square zero and commutes with the scalar restriction
of the complete-graph generator on the zero-sum subspace. Exponentiation
therefore gives the stated strictly positive visible deviation for
every positive finite lag. The coarse KL grows from zero by strict
positivity of the divergence away from the reference. The fine process
still contracts its reference divergence.

{{eq.rg_observation_vfe_gap}}

For a fixed outcome $o$ of positive evidence $Z(o)$, replace the
stationary reference by the fine posterior $\rho_o$ and restrict the
fine carrier to its positive support. The fine recognition law must
have support there. The negative log evidence is common because the
coarse joint is the pushforward of the same fine joint. It cancels in
the difference of the fine and coarse variational free energies.
Averaging the likelihood under the prior conditional exactly recovers
the marginal posterior; keeping the prior conditional on each
posterior-positive block additionally requires constant likelihood
on the prior support of that block. Changing the observation or
re-fitting a different coarse generative model can change evidence
and therefore falls outside this comparison.

## Coarse filtering with a physical observation law

A single-step filter requires the forecast on the retained bins and the
observation law conditional on those bins. The exact joint law sums fine
forecast mass times the physical emission over the states in each bin.
Its effective emission averages the fine emission under the fine forecast
conditional within that bin. A bin of zero forecast mass may use any
normalized emission in the joint-law representation. Conditioning on
positive evidence recovers the projected fine posterior. The [Lean
interface](../../../formal/README.md) verifies predictive and posterior recovery
with the corresponding finite kernel and prior.

The comparison propagates the stationary conditional lift of the initial
coarse state and averages the physical emission with the stationary
within-bin law. Strong generator lumpability supplies an exact forecast for
every fine preparation. Block-constant emissions supply exact conditional
observation probabilities for every forecast. With these conditions, the
finite filter can iterate exactly for the same initial retained law and
positive-evidence observations. [White, Mahony, and Brushe](https://doi.org/10.1109/9.895565)
give the mathematical context for reduced filters under lumpability. The
generators, emissions and preparations in this comparison are synthetic.

For the positive joint tables used here, marginalizing over observations
splits joint relative entropy into forecast divergence and a forecast-weighted
emission divergence. Marginalizing over bins splits the same quantity into
observation evidence divergence and an evidence-weighted posterior
divergence. At each observed outcome, optimized variational free energy is
negative log evidence under the chosen model. Its expected excess under
the exact outcome law is therefore the evidence divergence. Agreement of
this score leaves open whether the retained posteriors agree.

The channels and initial laws are extracted from `models/rg_filter_channel.md`
through the admitted GNN source, not configured in code. The `filter_model` key
of `rg-memory/summary.json` retains the extracted tables with the file's byte
hash and a table fingerprint, and the receipt check binds that hash to the
source epoch.

The executable study crosses closed and initial-slip generators with
block-constant and hidden-sensitive emissions. It also runs a separate
masked-posterior control at lag zero with opposite within-bin deviations.
Each model assigns probability \(1/2\) to each outcome. The exact
probabilities of the first bin conditional on the outcomes are \(13/20\)
and \(7/20\). The reference-lift model assigns \(1/2\) to each. The
[manuscript results](../../manuscript/sections/04g_coarse_graining_results.md) report
the error comparison and the resulting posterior loss in nats.

Read the control directly in `rg-memory/arrays.npz`. The
`filter_exact_joint` and `filter_reduced_joint` arrays index control,
lag, retained bin and outcome. The `filter_times` array includes zero.
The final axis of `filter_budget` records joint, forecast, emission,
evidence and posterior divergences in that order.
`rg-memory/summary.json` reports residuals for the relative entropy
identities and the declared limiting cases. The study exports
`figures/rg-filtering-budget` in PDF, SVG and PNG.

## Absorbing dynamics and survivor conditioning

The fixed-census control uses a column-substochastic living kernel $M=P\operatorname{diag}(s)$. Keep killed trajectories as a single absorbing outcome when evaluating the complete predictive law. Closure of $P$ answers a movement question. Closure of $M$ answers a survival question as well. The notions coincide when survival is constant within each source block and movement is already closed. Explicit evidence $Z_t^{\mathrm S}$ is the sum of the retained living masses. Normalizing those masses gives the bin law conditional on survival. The operations retain different estimands.

`rg-memory/arrays.npz` has the survival arms ordered closed control, first hidden type, second hidden type, matched survivor readout, and the census cycle. `survival_exact_law` and `survival_reduced_law` record mass on bin A, bin B and the absorbing outcome over the censuses of the study. `survival_budget` records full-law, Bernoulli evidence, and weighted survivor KL in nats. `survival_closure_defect` is the maximum absolute live-block intertwining residual in each arm. The `summary.json` checks bind the chain-rule identity, the exact constant-survival control, and the independent rational witness at the second census. The full and focused producers write `figures/rg-survival-conditioning` as PDF, SVG and PNG.

## Relationship to the cited variational synthesis

{{eq.paper_rg_operators}}

The published grouping and reduction sequence is adapted from Section 2.3, Equations 7–10 of Friston and colleagues (2023), DOI 10.3390/e25070964. Grouping uses sparse coupling and a particular-partition construction; reduction retains slow descriptors. The fraktur operators in this schematic are distinct from the finite complementary projection and from an aggregation matrix. The finite implementation declares its partition and does not execute that paper's individuation procedure.

The source's evolutionary lemma in Section 2.4, Equation 11 adds a likelihood identification between genotypes and phenotypic paths at evolutionary steady state. The subsequent least-action and variational arguments introduce further dynamical assumptions. The finite generator identities above neither establish that identification nor convert a state trajectory integral into a path-law expectation. The source's Equations 16–18 express divergence minus log evidence: the consistent variational bound is on **negative** log evidence, and negative free energy supplies a lower bound on log evidence. This sign is retained even though an accompanying source remark uses different wording.

The primary publisher PDF was consulted through the web reader. This note does not assert that the source's full process theory has been reproduced; see the [reproduction map](../../reproduction/variational-synthesis-reproduction-map.md) for the source and software scope. The distinction between grouping, transformed dynamics, exact closure and a declared approximation is the point of the finite exercise.

## Implementation-facing acceptance obligations

The executable controls should retain exact fine propagation as the reference, keep an explicit initial law, and compare nonstationary lifted and off-lift laws. A full-equation residual combines instantaneous, forcing and independently integrated history terms. An independent Volterra reconstruction should converge under quadrature refinement. Direct and Schur resolvents should agree in the positive real domain. The analytic initial-slip family is a control for falsely dropping forcing when the kernel is zero. Numerical tolerances and configured outputs belong to the source-bound study receipt rather than to this derivation.

These CTMC derivations remain analytical even after numerical controls pass. Lean matrix algebra addresses finite factorization identities under supplied propagator composition. The exponential, Volterra and resolvent derivations use the analytic CTMC hypotheses stated in this note.


## A checkable finite event-preservation criterion

Use source columns, a finite movement matrix P, a nonnegative event weight w,
a deterministic aggregation C and a stochastic right-inverse lift L (C L=I).
For a single census set M=P diag(w). For lag t, the implemented event requires the
weight at every intervening census and uses M^t. It is not a single terminal
observation unless the supplied lag kernel and terminal weight encode that event.
The candidate coarse weighted kernel is C M^t L. For any initial law p, the
weighted block error is (C M^t - C M^t L C)p. It vanishes for all preparations
if and only if every fine-source column vanishes: test the point masses.
Equivalently, each weighted target-block sum equals the proposed reduced
weighted row for the fine source's coarse label. This is proved in
`weighted_block_preservation_iff_rowwise` (the theorem also allows rectangular
source/target carriers).

`check_event_preservation` makes lag, event weight, aggregation, lift and the
preparation domain explicit. It separately measures unweighted movement
closure, the maximum entry of the weighted block defect, independently
evaluated point-mass errors, event likelihood error and normalized readout error.
The first defects of this list range over all fine initial laws via their point-mass
basis. The final defects of the list use supplied preparation columns or every point mass by
default; conditional errors omit and identify exact zero-evidence preparations.
The function does not infer an event from a normalized survivor readout.

The fourth survival case, **Matched survivor readout**, keeps the hidden subtype
parity under the same movement matrix and assigns survival weights
\((0.9,0.5,0.9,0.5)\) from the pure start \((1,0,0,0)\). Fine evidence is \(0.9^t\) and
fixed-lift evidence is \(0.7^t\). The living-bin conditionals follow the same
coarse movement from bin A. At the second census the full living and cemetery laws are
\((810,486,304)/1600\) and \((490,294,816)/1600\). The living readouts are \((5/8,3/8)\),
while their survival evidence is \(81/100\) and \(49/100\). The Bernoulli evidence KL
is positive; the conditional survivor KL is zero to machine roundoff. Equality
of a normalized readout therefore does not establish preservation of the event
joint law. This finite criterion remains distinct from Friston and colleagues'
grouping/reduction operators.

## A fixed-lag readout does not certify repeated reduced dynamics

The lagged candidate in `check_event_preservation` evolves the fine living
operator for the complete lag before applying the fixed lift/readout comparison.
It is not the power of the single-step reduced operator. The latter reconstructs
within-bin composition after every intervening census. The single-step weighted
intertwining suffices to identify the predictions at all horizons. Its
lag-specific counterpart alone does not.

The signed-operator split in the manuscript's registered
`rg_survival_lag_split` equation separates the fixed-lag preparation defect from
the repeated-reduction defect. Preserve the matrices before taking maximum
absolute entry norms. The norms of signed contributions need not add to the
norm of their sum.

The cycle control uses a deterministic cycle of states, adjacent-pair bins,
uniform conditional lifting and a common source survival probability. A
fine movement over consecutive censuses exchanges the bins exactly. Single-step reduced
propagation loses the unresolved phase, so composing it cannot recover that
exchange. Retained cycle arrays compare the fine, once-per-lag and iterated
living/cemetery laws, their event and conditional KL terms, and the signed
operator contributions. Independent finite-path arithmetic checks the witness.
It separates exactness at a single lag from a semigroup claim without changing the
definition of survival between censuses.

## Support-aware information budgets

`event_information_budget` returns an `EventBudgetResult` with an explicit
support status. When either event evidence is exactly zero, its conditional KL
is `None`. The weighted conditional contribution is zero if exact event mass
is zero, and infinite if positive exact mass lacks projected event support.
An atom with positive exact mass and zero projected mass yields infinite joint
KL. No epsilon floor, NaN or invented uniform conditional changes this domain.
The existing positive-evidence budget is unchanged.

`supported_joint_information_budget` similarly
retains undefined forecast/evidence conditional rows. Zero exact-mass rows
contribute zero; positive exact mass with a zero reduced row contributes
infinity. The numerical vector is extended-real, so comparisons involving
infinity use direct equalities, not subtraction of infinities. The positive
synthetic filtering controls continue to use their finite chain-rule residuals.
