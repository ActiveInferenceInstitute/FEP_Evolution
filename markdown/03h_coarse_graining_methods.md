## Moran dynamics, renormalization, and the limits of coarse prediction

The classical dynamical object is a finite conservative continuous-time generator with a declared event clock. Reduction chooses retained variables and a lift for unresolved state, then asks whether the resulting law predicts the aggregated fine process. The FEP-oriented use of a coarser state description therefore inherits a dynamical closure obligation. A preserved stationary law, a contracted divergence, or a plausible scale diagram alone does not provide that closure.

### Partitions, information aggregation and the generator closure condition

The variational synthesis uses grouping and reduction as distinct operations. Its grouping step identifies interacting particles from sparse coupling, while reduction retains descriptors associated with their slower dynamics. The alternating construction in the published account is represented schematically by:

{{eq.paper_rg_operators}}

This diagram summarizes the source's grouping and reduction sequence across scales. In the source, slow coordinates alone do not identify a particle: the grouping and particular-partition assumptions do additional work [@friston2023]. Our finite analogue fixes the partition explicitly, supplies transformed conservative dynamics and a clock, and tests predictive closure. It therefore isolates a tractable part of a multiscale program without claiming to recover emergent Markov blankets, a path-space fitness functional, or the source's genotype-to-phenotypic-path likelihood identification.

The source's subsequent evolutionary and variational lemmas require further hypotheses. In particular, identifying a genotype's likelihood with a phenotypic path probability is an assumption about the evolutionary steady-state construction; it is not supplied by a generator reduction. The equation-consistent variational statement bounds negative log evidence, with negative variational free energy furnishing a lower bound on log evidence. Our finite posterior identities elsewhere in the manuscript do not establish the source's classical autonomous least-action dynamics [@friston2023].

A stochastic coarse-graining map {{sym.T}} contracts ordinary Kullback–Leibler divergence but does not generally commute with selection:

{{eq.coarse_graining}}

For a deterministic partition, selection commutes with aggregation when reproductive weights are constant within each group. Transmission also commutes with aggregation if all fine ancestors in each ancestral group assign the same total probability to each descendant group. This is the finite block-transition condition applied to the transmission kernel [@buchholz1994]. Aggregation is therefore tested for information loss and for failures of predictive closure. A finite pushforward is not a derivation of a renormalization group. Likewise, an integral along a specified trajectory differs from an expectation over a probability law on paths; no stochastic action or stationary density is inferred from the discrete construction.

To implement an actual dynamical reduction, we transform a continuous-time Markov generator, its state space, couplings, and clock. This supplies a solvable finite analogue of scale elimination rather than a claim to implement the variational synthesis's entire particular-partition construction. Renormalization requires explicit transformed dynamics [@wilson1983]; projecting plotted coordinates alone cannot establish it.

The fine law uses a column-conservative generator {{sym.generator}}. A declared partition supplies aggregation {{sym.aggregation}} and a stationary conditional lift {{sym.lifting}} from the positive stationary law {{sym.stationary}}:

{{eq.generator_rg}}

The reduced matrix is a valid generator, but validity and stationary agreement do not establish predictive closure. Kemeny and Snell characterize a finite Markov quotient that works for every starting law by the equality of transition sums into each destination block [@kemenysnell1976]. Buchholz distinguishes the quantities preserved by related forms of exact aggregation [@buchholz1994]. Here we state and test the generator condition directly. Strong lumpability characterizes exact propagation by this reduced generator for every fine initial law and all times. The intertwining implies the propagator identity by the matrix exponential series. Conversely, differentiating that identity at time zero on each pure fine state gives the generator intertwining.

{{eq.rg_closure}}

### Nested state reductions on a common physical clock

For nested deterministic partitions, each stationary conditional lift is defined from the stationary law at its own scale. Their composition equals the direct stationary conditional lift to the finest scale. The reduced generators, aggregation maps, lifts and time dilations therefore compose algebraically:

{{eq.rg_hierarchy}}

The first reduced generator is the inner parenthesized transformation in Equation {{eqref.rg_hierarchy}}. Its algebraic composition does not require lumpability. The displayed intertwining hypotheses are additional conditions that make successive coarse predictions exact for every fine initial law. The product time dilation fixes the common physical clock; comparing generators at unaligned clocks would obscure the claimed recovery. This hierarchy is an explicitly constructed renormalization map, without a claim that its examples establish a critical fixed point or universality class [@wilson1983] [@polchinski1984].

The independent-coordinate benchmark eliminates fast coordinates in successive reductions, checks composition of generators, aggregations and conditional lifts, and verifies the rescaled slow eigenvalue. A heterogeneous counterexample violates lumpability. Eliminating the hidden components gives the following exact memory kernel, whose effect depends on the generator and the initial-law class.

{{eq.rg_memory}}

### Moran birth–death count process and prediction protocol

The evolutionary application is a continuous-time Moran birth–death process with selection and symmetric offspring mutation. Moran's original work motivates reproduction by individual birth-death events rather than simultaneous generational replacement [@moran1958]. Our count generator supplies exact population dynamics before threshold binning into lower and higher focal-type abundance. The focal type has relative fecundity equal to the exponential of the selection coefficient. At each event a parent is drawn with probability proportional to fecundity, the offspring takes the other type with the symmetric mutation probability, and it replaces a uniformly chosen individual. The upward rate from a focal count is therefore the probability that the offspring is focal multiplied by the number of nonfocal individuals, and the downward rate is the complementary probability multiplied by the focal count. Replacements that leave the count unchanged are omitted, so the total attempt rate equals the population size per unit time, and mutation keeps the boundary counts nonabsorbing. The configured process has population size {{paper.config.renormalization.population_size}}, selection coefficient {{paper.config.renormalization.selection}}, and mutation probability {{paper.config.renormalization.mutation_rate}}. Counts up to the integer midpoint of the population size form the lower bin and larger counts form the upper bin. This differs from the discrete Wright–Fisher benchmark elsewhere in the manuscript. The coarse generator is derived from stationary conditional rates, while its prediction errors compare the complete fine propagator with the coarse propagator for every pure fine initial state. Positive evaluation times do not fit the generator. The local event rates and time units are explicit model choices; matching a population size does not align the clocks of different reproductive processes.

The fine count process is the reference mechanism for the Moran reduction. Prediction tests expose the initial-law class and time interval on which a reduced description is useful. Retaining memory or unresolved initial-state forcing is a model extension with its own objects, rather than a correction that can be inferred solely from a fitted stationary distribution. Biological use would need event-rate and state measurements at the clock to which the reduced process is compared.

### Composed-lag defects across nested scales

A composed-lag prediction evolves the final lifted transition law, applied to a conditionally prepared final aggregate, through successive lags on the common clock. Compare uninterrupted fine evolution with restarting the second lag from the final conditional lift. The difference is the Chapman–Kolmogorov defect. Resolve the discarded fine-space directions into the complement of the first projection and the further directions removed by the final projection:

{{eq.rg_nested_semigroup_defect}}

The nested projections commute and their product is the final projection. The split inserts their complementary directions at the boundary between lags. The first term measures what would be lost by resetting fine state to its intermediate conditional lift at that boundary. The second term measures the additional loss when resetting the intermediate state to its final conditional lift. Equivalently, its middle projection can be expressed entirely in intermediate coordinates, with the exact projected first propagator on either side and the lags converted to the first clock. Substituting the exponential of the first reduced generator would require a separate closure assumption. This construction keeps the signed matrices until their sum is formed. The maximum column total-variation norms of the separate matrices are diagnostic magnitudes and need not sum to the norm of the direct defect.

First-level strong lumpability annihilates the fine hidden contribution, while direct final-level strong lumpability annihilates the contributions independently, including when the intermediate law fails to close. The closure test for arbitrary initial laws still uses the generator intertwining rather than the projected semigroup alone. The composed-lag test starts from a final conditional lift; it measures effects of hidden composition created during the first lag rather than forcing imposed by an unresolved initial preparation.

The executable comparison evaluates equal lags at the configured positive prediction times. The independent-coordinate control has exact closure at each level. A coupled cube makes the slow flip rate depend on the discarded coordinates. A third control makes only the middle flip rate depend on the fastest coordinate, which exposes intermediate failure while the final slow coordinate still closes. The evolutionary example first divides each Moran threshold bin into contiguous count intervals and then combines them back into the threshold bins. Direct fine propagation supplies the reference in every case.

### Memory kernel, initial forcing and resolvent transfer

For the scaled fine generator in Equation {{eqref.rg_memory}}, the fine law is now evaluated at the physical time corresponding to the coarse clock. The lift and aggregation define a projection. The retained law and unresolved component have the exact block evolution:

{{eq.rg_projected_blocks}}

The unresolved component {{sym.rg_unresolved}} is a signed vector in the complementary subspace, not a probability law. The off-diagonal blocks and the memory kernel likewise need not be stochastic kernels; the unresolved block need not itself be a conservative Markov generator. Variation of constants in that block gives the complete retained equation:

{{eq.rg_full_memory}}

This identity keeps the convolution over the retained history and the forcing from the unresolved initial state. The kernel agrees with Equation {{eqref.rg_memory}} on the unresolved subspace. A conditionally lifted initial law has zero unresolved component even when its retained law is not stationary. An arbitrary fine initial law need not satisfy that restriction. Dropping memory and initial forcing defines the local Markov approximation whose admissible initial laws and time interval must be declared [@zwanzig1961] [@mori1965] [@chorin2000].

The same elimination has a frequency-domain representation. With the positive real inverse-time variable {{sym.rg_laplace_rate}}, the transformed memory, retained resolvent and arbitrary-initial-law transfer satisfy:

{{eq.rg_resolvent_transfer}}

For the stationary conditional lift used here, the projection is orthogonal in the stationary inverse-probability weighted inner product. The fine generator and unresolved compression are dissipative in that metric, so the positive real Laplace domain supplies the required inverses without an assumption of detailed balance. For a different lift or projection, existence of the inverses would need separate justification. The memory-dependent Schur complement changes the retained response as a function of the transform variable; it cannot generally be replaced by a single fitted generator.

### Closure classes and initial-state dependence

There are separate ways to remove terms from the exact equation:

{{eq.rg_closure_classes}}

The first row is the all-initial-laws intertwining condition: unresolved state cannot affect the retained velocity. The second row instead makes the lifted subspace invariant. It removes the history kernel but can leave a nonzero forcing term for an initial law outside that subspace. The last row is only an initial-law restriction. Neither a vanishing lifted memory kernel nor an exact lifted semigroup certifies closure for arbitrary fine laws.

A direct test compares pure starts in the same aggregation block. In the shared physical clock, the difference in their initial rates of entry into a target block is the difference between the corresponding fine generator columns summed over that target block. For distinct source and target blocks these sums are ordinary rates of leaving the source block for the target. Their equality for every pair within every source block is equivalent to strong lumpability. The corresponding test in data would prepare distinct fine compositions with the same coarse initial value and compare short-time transition probabilities on a common observation clock.

The numerical controls therefore distinguish lifted nonstationary laws from off-lift laws. They compare the exact aggregated matrix-exponential velocity with the sum of instantaneous, forcing and separately integrated Gauss–Legendre convolution terms. A separate Volterra integration reconstructs the retained path and checks refinement of its quadrature. Resolvent checks compare the direct fine inverse with the Schur expression and the arbitrary-initial-law transfer. The numerical comparisons evaluate these finite analytical identities under the specified grid and initial conditions. Kernel magnitude, projected semigroup defect, worst-case prediction error and complete-equation residual measure different properties; none substitutes for the others.

Memory-aware reduction has a distinct theoretical basis from renormalization terminology. Zwanzig's projection formalism produces a non-Markov contribution to macroscopic dynamics [@zwanzig1961]; Chorin and colleagues connect resolved evolution, memory, and unresolved initial conditions in optimal prediction [@chorin2000]. Our finite linear elimination follows that separation of terms, while its matrix-exponential calculation is specific to the stated generator. A stationary conditional lift chooses how unresolved states are initialized. It does not make their later influence vanish, and an approximate aggregate must be evaluated over the initial laws and time range used for prediction.

\autoref{tbl:rg-memory-configuration} lists the settings retained for the memory-aware reduction: the clock scale, admissible initial-slip perturbation, integration refinement, quadrature order and positive Laplace parameters.

{{rg_memory.configuration}}

: Settings of the memory-aware generator reduction, with the fine census, clock scale, integration grids, quadrature order, Laplace parameters and the bounds that admit a computation. {#tbl:rg-memory-configuration}

### Relative entropy and free-energy concordance on a stationary conditional lift

For a deterministic partition and strictly positive stationary reference, the fine relative entropy splits into divergence of the coarse probabilities and expected conditional divergence within the observed blocks. The fine-to-lift divergence computes that conditional residual directly:

{{eq.rg_entropy_chain}}

In each visited block, factor the probability ratio into the block mass ratio and conditional ratio, then sum their logarithms under the fine law. A block with zero fine-law mass contributes zero. The lift minimizes the fine relative entropy among all laws with the same aggregate, with equality exactly at the lifted law. This is a finite specialization of the connection between information loss and sufficiency [@kullback1951].

The fine Markov semigroup preserves the reference, so data processing bounds fine relative entropy across any earlier and later time, without detailed balance [@morimoto1963]. Subtracting the decompositions at the earlier and later endpoints gives a budget for a rise in the observed divergence:

{{eq.rg_entropy_budget}}

The fine entropy contraction is nonnegative. A positive visible gain requires a larger loss of within-block relative entropy over that interval. Strong lumpability supplies an autonomous Markov semigroup preserving the coarse reference, so the visible term then contracts for every fine preparation. A conditional-lift preparation also prevents the visible divergence from exceeding its initial value. That guarantee compares only with the initial preparation. A lift at the start of a later interval is sufficient to apply the same bound there. The entropy study includes the controls and an off-lift preparation that starts at the stationary coarse readout.

For a fixed observed outcome with positive evidence, take the fine posterior as the conditional reference. Conditionals are formed on its positive support and empty retained blocks are removed. A recognition law supported there shares the same observation evidence at either resolution because the coarse joint is obtained by marginalizing the fine latent states. Applying the same conditional decomposition gives:

{{eq.rg_observation_vfe_gap}}

Equality requires the recognition law to match the posterior conditional within every occupied block. Averaging the likelihood within each block under the prior conditional reproduces the marginal posterior by Bayes' rule. If the fine likelihood is constant within each block, the prior and posterior conditional lifts also agree on posterior-positive blocks. A varying likelihood can change those conditionals while leaving the marginal posterior correctly computed by the averaged likelihood. The stationary dynamical reference and the fixed-observation posterior play separate mathematical roles. The common conditional identity connects them without identifying an evolving observation record with a fixed-evidence variational objective.

### Coarse filtering with a forecast and an observation law

A state aggregation and a measurement each discard information. The filtering problem therefore includes the dynamics of the retained state and the distribution of observations conditional on that state. White, Mahony, and Brushe derive reduced filters under exact lumpability conditions that involve transitions and observations [@white2000lumpable]. Here we expose the errors in a finite single-step comparison between the true projected model and a filter based on a stationary conditional lift.

Propagate a fine law for the declared coarse lag and attach a physical observation kernel. The joint law for retained state and observation specifies the effective emission as an average against the conditional fine forecast in that bin. The comparison lifts the initial law before propagating and then uses the reference composition to average emissions. These are distinct approximations. Define the effective emission on occupied bins. Any normalized emission on a zero-mass bin gives the same joint law.

{{eq.rg_filtering_joint}}

For any outcome of positive evidence, conditioning this joint law recovers the exact projected posterior. The formal supplement verifies this projection with the upstream finite-law and kernel interfaces. Strong generator closure is sufficient for recovering the forecast for every fine initial law. A physical emission constant within each bin is sufficient for recovering the observation law for every fine forecast. Under these conditions, induction through successive forecast and observation steps recovers the exact retained-state filter when given the same initial retained law and the same observations. A forecast-dependent emission may still yield exact agreement for particular forecast preparations.

Write the observation marginals and retained posteriors of the joint laws as the evidence and posterior terms in the second line below. For the strictly positive probabilities in the synthetic design, the applications of the KL chain rule yield the following decomposition.

{{eq.rg_filtering_error_split}}

The first line attributes joint error to forecasting the retained state and transferring the observation law. The second splits the same error into excess expected optimized variational free energy when scoring observations and a residual posterior error averaged over those observations. At each outcome the optimal free energy equals its negative log evidence under the chosen model. Averaging the difference in these optimized values under the fine predictive outcome law gives the evidence KL. Thus an observation-only score can miss errors in the inferred coarse state.

The numerical controls reuse the strongly lumpable product generator and the lift-invariant slip generator. A within-bin perturbation of a uniform stationary preparation preserves the initial coarse law. Crossing the generators with emissions that either respect the bins or resolve their hidden state gives a closed control, forecast error alone, emission error alone, and forecast and emission errors together. A separate preparation imposes opposite hidden deviations in each bin. Its initial observation marginals agree exactly while the inferred bin depends on the outcome.

### Survival evidence and composition among survivors

A reduction of movement can preserve all projected transitions while discarding the state dependence of survival. Use a discrete census with a stochastic living-state movement matrix and source-state survival probabilities. At each step a state first survives with its declared probability and then moves by the corresponding movement column. Removing the mass that dies gives the substochastic living matrix. Appending an absorbing outcome that carries the missing mass of each column recovers an ordinary stochastic matrix. This is the finite absorbing-chain setting used by Darroch and Seneta for quasi-stationary distributions [@darrochseneta1965]. Here the comparison concerns finite horizons and specific starts.

Let {{sym.aggregation}} aggregate living bins and {{sym.lifting}} lift them with a fixed conditional composition. Use an overbar for the induced living matrix and a tilde for its predictions. Keeping the unnormalized living masses preserves the event evidence across steps. The closure identity and its all-starts interpretation are

{{eq.rg_survival_closure}}

Sufficiency follows by iterating the intertwining identity. Necessity for exact single-step living mass for all preparations follows by testing every fine basis vector. The cemetery state is kept as its own block, so the missing living mass also determines its transition probability. This is the block-sum criterion applied to the extended dynamics [@buchholz1994]. If movement closes and survival is constant within each source bin, the living matrix also closes. For exact closure, the survival probability must agree for all sources in each bin because it is the sum of the retained column. When the common probability is positive, division by it also forces the aggregated movement columns to agree. A bin with zero survival imposes no condition on its movement columns. Thus heterogeneous survival within a bin can invalidate the reduction even when movement by itself closes.

The event-preservation criterion can be checked on a finite basis of preparations. Hold the census step, partition, lift and survival law fixed, and compare each fine source's unnormalized living mass in every retained target bin with its reduced prediction. Equality for every source and target bin is necessary and sufficient for equality under every initial probability law. Point masses establish necessity, and linearity establishes sufficiency. Iterating the single-step intertwining then preserves the full living law at every horizon. This weighted-block condition tests a declared event and state readout separately from the grouping and reduction operators of the cited generative-model framework.

Write {{sym.rg_survival_evidence}} for the survival evidence and {{sym.rg_survivor_law}} for the conditional living-bin law, each with a tilde for the approximate model. At positive evidence under the models with the required common support, appending the cemetery outcome gives

{{eq.rg_survival_kl}}

Over living bins, the ratio of exact to approximate mass factors into the survival ratio and the conditional-bin ratio. The absorbing outcome adds the second term of the Bernoulli divergence. A zero exact survival probability has zero conditional contribution by the chain rule, although a conditional state law at that outcome is undefined. A zero comparison survival probability with positive exact survival creates a support failure. The Bernoulli term is the excess expected optimized variational free energy when the scored record is binary alive or dead. The conditional term measures extra information missing from that record. For an observed survival event, optimized free energy is the negative natural logarithm of its evidence.

The support-aware budget leaves a conditional undefined when either conditioning evidence is exactly zero. Zero exact event mass contributes zero to the weighted conditional term. Positive exact mass on an atom absent from the comparison law yields infinite joint divergence. The filtering comparison likewise retains the domain of undefined conditional rows. These support cases are handled separately from the finite residuals of the positive-probability controls.


The synthetic study has {{witness.survival.bins}} living bins and {{witness.survival.types}} unresolved types. Movement retains type and switches bins with probability {{witness.survival.switch}} per step. The closed control survives with probability {{witness.survival.control}} everywhere. In the heterogeneous control, the first type survives with probabilities {{witness.survival.first_a}} in bin A and {{witness.survival.first_b}} in B. The second survives with probabilities {{witness.survival.second_a}} and {{witness.survival.second_b}}. A uniform lift gives survival {{witness.survival.lifted}} in each bin. The initial preparations are pure first or second type in bin A. They have exactly the same coarse start. Independent rational calculations check the fixed-lift and fine predictions. Its integer clock is separate from the continuous generator clock used in the preceding experiments.

The matched-survivor-readout control holds survivor composition fixed while changing inclusion probability. Movement preserves hidden subtype identity, and its survival weight is independent of the retained destination bin. The fixed lift averages those subtype weights. Exact and reduced survivor-bin conditionals therefore agree at every census even when their event likelihoods differ. This supplies a control for the weaker claim that a normalized readout alone preserves the event.

### Fixed-lag readouts and repeated reduction

A second comparison separates alternative uses of the same lift. The first propagates the fine living process for the complete lag and only then reads out the retained state. The other reconstructs within-bin composition after every census and propagates the single-step reduced matrix repeatedly. Equation {{eqref.rg_survival_lag_split}} splits their all-starts discrepancy into a fixed-lag preparation error and the error introduced by repeated reduction. The split is an identity of signed operators. The maximum absolute entry norms used as diagnostics need not add to the norm of the total discrepancy.

{{eq.rg_survival_lag_split}}

The fixed-lag criterion alone tests the first contribution. A single-step strong intertwining annihilates the contributions at every horizon. Closure observed at a longer lag does not supply that single-step condition. The synthetic cycle control moves deterministically through {{witness.survival.states}} fine states, groups adjacent states into {{witness.survival.bins}} bins, uses a uniform lift within each bin, and applies the same survival probability {{witness.survival.cycle}} to every source. After a complete {{witness.survival.lag}}-census movement, the original bin determines the destination bin exactly. Reconstructing unresolved composition at the intervening census instead removes the phase information needed for that prediction. Independent path arithmetic checks the living and cemetery laws of all {{witness.survival.constructions}} constructions.

### Scheduled encounter histories and coarse records

Use a finite biological state {{sym.encounter_state}} at each census and a fixed observation schedule through census {{sym.encounter_end}}. A state-transition kernel advances the biological process. At a scheduled census the likelihood of a record depends on the state reached. A missed detection is a possible record with its own likelihood. At a census without a scheduled reading, sum over the observation alphabet, which contributes a constant likelihood of one after propagation. A state-dependent decision to attempt a reading would need an additional observation factor. Pradel's multievent construction separates the state from the observed encounter, including uncertain state assignments [@pradel2005multievent]. This observer's record is distinct from the organism's cue used for action in the ecological controller.

Write {{sym.marked_step}} for the matrix whose entry at target and source is the probability of the target state and a specified record conditional on the source. For a state emission it is the transition matrix multiplied on the left by the diagonal matrix of observation probabilities. In Equation {{eqref.encounter_forward_backward}}, the forward mass starts at the normalized prior and the backward likelihood starts at one at the last census. The superscripts on the record-indexed matrices refer to observations. The product of the forward and backward messages at a state gives its joint probability with the entire observed sequence, as in classical hidden Markov likelihood calculations [@baum1970hmm].

{{eq.encounter_forward_backward}}

At positive {{sym.encounter_evidence}}, dividing the componentwise product by it gives the smoothed state law at the chosen census. A zero-probability record has no normalized posterior. Under the declared model the minimum variational free energy for a supported observed sequence is its negative log evidence. For a biological forecast beyond census {{sym.encounter_end}}, propagate the final filtered law to the specified deadline under the declared transition law. The conditioning record and forecast target are separate random variables.

The map {{sym.rg_state_readout}} sends each fine state to its retained label, and {{sym.aggregation}} is its aggregation matrix. Exact preservation of the joint single-step law of the next retained state and each record for every initial law is equivalent to the marked intertwining in Equation {{eqref.rg_marked_closure}}. Here the observation alphabet is held fixed, and the candidate coarse matrices must together specify a stochastic step when summed over the record. Testing each pure fine starting state gives necessity. Linearity gives sufficiency for a mixture of starts.

{{eq.rg_marked_closure}}

Induction on censuses then preserves the raw joint mass of all observed prefixes with the current retained state. Backward induction from the constant terminal likelihood gives a future-record likelihood that is constant on each retained state block. With positive evidence these statements recover the retained filter and smoother. For destination-state emissions, ordinary transition lumpability plus an emission constant on each destination block suffices to give the marked identity [@white2000lumpable]. A fixed future-record likelihood can factor through a state partition even when the marked identity fails for other records. Equation {{eqref.rg_future_evidence_factorization}} is the exact single-event test: matching a fixed coarse likelihood for every fine preparation requires equality pointwise, as follows by applying the evidence equality to point masses. The same condition transfers unnormalized posterior mass and hence the normalized aggregated posterior wherever the evidence is positive.

{{eq.rg_future_evidence_factorization}}

One may instead leave the fine state dynamics fixed and merge readout symbols. For a declared future target {{sym.encounter_target}} and coarse record {{sym.encounter_coarse_record}}, the probability law given that record is a mixture of the laws given its fine records. Merging preserves the predictive law exactly when those laws agree on each positive-probability record in the merged class, as stated in Equation {{eqref.encounter_predictive_readout}}. The conclusion depends on the declared preparation, deadline and target. A match for a given target can coexist with information loss for another or with failure of an autonomous coarse state model.

{{eq.encounter_predictive_readout}}

### A finite ascertainment benchmark across reproductive censuses

The synthetic benchmark augments a Wright–Fisher process of {{witness.phase.offspring}} independent offspring draws with a persistent alignment phase that affects reproduction when the census is mixed. The initial law gives equal mass to the mixed phases. Conditional on those phases the focal parent's probability for each independent offspring draw is {{witness.phase.parent_first}} or {{witness.phase.parent_second}}. While the count stays mixed, the phase is persistent: its probability of remaining in the same phase is {{witness.phase.persist_first}} in the first phase and {{witness.phase.persist_second}} in the second. Loss and fixation absorb. The {{witness.phase.arms}} observation arms share these transitions and differ only in the survey at the first census. The target is the true second-census state with {{witness.phase.targets}} categories with the mixed phases combined.

At the first census the detailed alphabet has a high and a low observed-mixed grade, confirmed loss, confirmed fixation, a missed detection and a zero-probability control record. In the baseline, each mixed grade has probability {{witness.phase.baseline_grade}} in either mixed phase, and each exit is recognized with probability {{witness.phase.baseline_detection}}. In the phase-sensitive arm the mixed grade probabilities become {{witness.phase.phase_high}} and {{witness.phase.phase_low}} in the first phase and reverse in the second. The third arm keeps the phase-sensitive mixed grades and changes the detection probabilities for loss and fixation to {{observation.loss_detection}} and {{observation.fixation_detection}}. Every state can return a missed record with its remaining probability. A coarse grade report merges the observed-mixed grades. A second coarsening keeps only whether a biological exit was detected and pools the mixed grades with missed detections.

Bayesian updating uses the same initial law and transitions in each arm. A Generalized Notation Notation (GNN) model specifies the common transitions and arm-specific likelihoods. Its native inference runtime computes posterior state laws for the supported records at each resolution. Exact finite arithmetic supplies evidence and target-probability references. Propagation to the second census compares future predictions rather than interpreting the posterior as an action. The all-starts state-closure criterion, the fixed-likelihood condition, and the single-preparation record test apply to distinct maps in this construction.

### Paired reads and exit-mass bounds on cause prevalence

Record {{paired.observers}} reports from the same known cohort during a census. Each read can report no detected exit, detected loss, or detected fixation. Each positive label certifies its stated cause, and the biological state is held fixed while the reports are taken. A cohort that remains mixed issues no positive exit report. The capture–recapture analogy is the overlap between matched records. Lincoln's banding circular used the relative frequency of banded individuals in recovered birds to reason about the unseen population [@lincoln1930banding]. Fienberg made the assumptions that extend capture histories to unseen cases explicit in a contingency-table framework [@fienberg1972recapture]. In our synthetic design the cohort roster is known and a miss by every observer is recorded. Its latent cause remains unknown. Nichols and colleagues estimated avian detection with a primary observer who announces detections to a secondary observer [@nichols2000double]. The independent-read calculation below assumes a different protocol with conditionally independent reports given the specified cause. Closed-population study design also considers temporal changes in detection, response to a previous capture, and unequal catchability among individuals [@otis1978closed]. A fixed census prevents biological transitions between reads while leaving each of those observation issues open.

Let {{sym.paired_cause_mass}} be the true mass of an absorbing cause at the read census. Its single-observer positive marginals are {{sym.paired_marginal_one}} and {{sym.paired_marginal_two}}, and {{sym.paired_overlap}} is their positive agreement probability. Specificity lets each marginal factor into prevalence and observer-specific sensitivity. Conditional independence gives the product of those sensitivities in the overlap. With positive overlap, Equation {{eqref.paired_cause_calibration}} recovers prevalence and the individual sensitivities from observable probabilities. This is a population-law identity. Estimating it from a finite sample would require uncertainty quantification, especially for rare causes and sparse overlap.

{{eq.paired_cause_calibration}}

This independence must hold at the declared cause resolution. Suppose the observer reports are independent given a finer visibility state and the cause. Marginalizing out visibility can induce dependence because the within-cause covariance of observer sensitivities becomes the covariance of their detections. This is the same conditioning mechanism as the shared-history offspring correlations in Equation {{eqref.shared_history_census_variance}}. It enters the observation kernel here and the biological sampling kernel in the offspring example.

The independent arm starts with the first-census law of the preceding Wright–Fisher example and assigns each observer sensitivity {{paired.sensitivity}} for each cause. The rival arm changes the first-census preparation by moving {{paired.reallocation}} of its total probability mass from fixation to loss. It holds the mixed-phase masses fixed. The rival divides the unconditional mass of each positive paired record by its new true cause mass to obtain the conditional probability of that record. The remaining conditional probability goes to a miss by every observer. All record probabilities agree with the independent arm, including the miss by every observer. These arms subsequently use the same biological transition to forecast the next census. A known common pre-census preparation and transition would fix the first-census cause masses externally. Here the point of the paired observation is to test whether inference can recover those masses when preparation is latent.

Allow arbitrary dependence within the cause-specific observation channel while retaining the same specificity. Let {{sym.paired_union}} be the probability that either observer reports the stated cause. This mass is a lower bound on its true prevalence. If an independent count supplies the true combined loss and fixation mass {{sym.paired_total_exit}}, subtracting the fixation union from that total gives an upper bound on loss. A compatible total lies between the sum of the observable unions and one. Equation {{eqref.paired_exit_bounds}} is sharp. For every loss mass in the interval, assign the observed positive loss and fixation cells to their certified causes and put the unallocated mass of each cause in its all-observer miss cell. The mixed phases always return a miss by every observer. Dividing the resulting joint masses by each supported state mass gives valid emission columns with the same observed pair law.

{{eq.paired_exit_bounds}}

The forecast of loss after a miss by every observer increases with true loss prevalence in this construction. The mixed phases have fixed masses and transition probabilities, loss and fixation are absorbing, and every feasible allocation shares the same positive probability of a miss by every observer. The varying contribution to the next-loss numerator is the current loss mass left after subtracting its observed union. Thus the same endpoint allocations attain the forecast bounds. These are intervals of observationally equivalent finite models under stated constraints. They are distinct from sample confidence intervals, such as the dependence-robust intervals that Sun and colleagues derive for population size under bounds on pairwise capture dependence [@sun2023dependence].
