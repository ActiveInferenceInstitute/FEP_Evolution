# Free energy, active inference, and evolution: a conditional synthesis and research program

This is a narrative synthesis and a mathematical extension map, not a systematic review. It builds on the [scholarship guide](scholarship/scholarship.md), [evolutionary source note](scholarship/evolutionary-scholarship.md), and [reproductive bridge analysis](../evolutionary_bridges.md). Equations below specify mathematical objects and prospective extensions; they do not report simulations or machine-checked theorems. The empirical examples remain synthetic unless explicitly identified as results of a cited biological study.

The productive synthesis connects different questions: how an organism infers and acts during its lifetime; how inherited differences alter descendants; and when a physical or statistical description permits these processes to share a variational representation. Their connections can be exact, conditional, or conjectural. A common vocabulary becomes scientifically useful when those statuses remain visible.

## 1. Upstream resources and their accountable roles

The project's generative-model specifications and admitted extraction/execution interfaces are grounded in [Generalized_Notation_Notation](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation). The [upstream source registry](../../config/upstream_sources.json) binds the numerical owners to exact revisions and file hashes. A GNN specification states a model's variables, dimensions, dependencies, observations, and parameters. It does not by itself identify a biological organism or guarantee that a particular numerical runner implements every possible GNN construct. Model parsing, parameter interpretation, inference execution, and resulting arrays need their own evidence.

Foundational Lean imports belong to [fep_formal](https://github.com/ActiveInferenceInstitute/fep_formal), as demonstrated by the selected `FepSketches` imports in [Evolution.lean](../../formal/Evolution.lean). Evolutionary results should reuse those exact interfaces under the admitted Lean and Mathlib pins. A citation to a formal catalog is different from importing its modules; an import is different from proving a new downstream result; and an accepted downstream theorem establishes its written proposition, including its hypotheses. No theorem in this note acquires machine-checked status from prose alone.

[cognitive](https://github.com/ActiveInferenceInstitute/cognitive) and [Active_Inference_Ontology](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology) supply the requested sources for ontology concordances. The current concordance associates local concepts with verified upstream terms and records whether each relation is close or related; it does not infer equivalence from a matching label. For example, a population frequency, an agent's recognition distribution, and a researcher's posterior can all be probability vectors while referring to different entities. Their shared data type does not justify an ontology equivalence. Repository availability or a matching label is insufficient evidence for a particular term identifier; versioned concept records and their definitions must be inspected.

These roles express the desired dependency direction: upstream model language and foundational mathematics, downstream evolutionary construction, and explicit semantic mappings. They avoid a circular argument in which a locally defined generative model, a locally assumed fitness objective, and a locally assigned ontology label are then offered as independent confirmation of one another.

## 2. The objects needed for a biological explanation

Let an individual carry an inherited type \(g\), an internal developmental or learned state \(\theta\), and a recognition distribution \(q\). Let \(e\) denote a world state, \(o\) an observation, and \(a\) an action. The agent has an internal model \(p_g(o,s\mid a,\theta)\) over observations and inferred states \(s\); the world has a separately specified observation and transition law. Those distributions may disagree. An inheritance kernel \(T(g'\mid g)\), an offspring law, and a census convention connect individual histories to population change.

This separation has a direct consequence. An action can improve inference under the organism's model while reducing descendants under the world law. A sensory model can be confidently wrong. A preference can favor survival, exploration, or a laboratory reward without equaling lifetime reproductive value. [Da Costa and colleagues' discrete-state synthesis](https://arxiv.org/abs/2001.07203) provides a process-model framework; a reproductive interpretation requires the additional ecological and inheritance interface.

The multiscale specification should record the following objects independently.

| Scale | State and update | Observable that could constrain it | Additional bridge |
|---|---|---|---|
| Perception | Recognition law over hidden causes | Cue-conditioned choices and prediction errors | A tested observation model |
| Action and planning | A policy distribution over feasible actions | Actions under manipulated costs and information | World consequences and policy constraints |
| Learning and development | Parameters or morphology changed during life | Longitudinal change and held-out predictions | Which changes survive reproduction |
| Reproduction and inheritance | Descendant counts, parentage, transmission | Census and parent-offspring records | A declared population sampling model |
| Ecology | Resources, density, spatial interaction | Resource trajectories and intervention responses | Joint ecological–evolutionary dynamics |
| Physical description | Stochastic trajectories and energy flows | Perturbation responses, currents, dissipation | Identified partitions and thermodynamic conditions |

The variational synthesis of [Friston and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC10378262/) gives a research program linking developmental and evolutionary dynamics through particular partitions and temporal separation. This project operationalizes a restricted finite bridge. A generation label does not establish physical timescale separation, and a simulated probability vector does not establish a particular partition in measured organisms.

## 3. Variational inference and action need separate objectives

For a finite generative model with positive evidence \(p(o)>0\), a recognition law supported where the joint law is positive has variational free energy, with every zero-recognition-mass summand defined to be zero:

\[
F(q;o)=\sum_s q(s)\log\frac{q(s)}{p(o,s)}
=D_{\mathrm{KL}}\!\left(q\Vert p(\cdot\mid o)\right)-\log p(o).
\]

Consequently \(F\ge-\log p(o)\), and equality holds at the exact posterior. This is a probability identity under its support conventions. It does not assert that every physical trajectory performs its minimization, or that lower free energy under a misspecified model means a better model of the biological world. At the boundaries of the simplex, ordinary logarithmic KL needs extended-real or explicit positive-support treatment. A Lean definition using totalized real division must not silently inherit the infinity convention used by a numerical implementation.

For prospective actions, a useful explicitly chosen finite objective is

\[
G(\pi)=\mathbb E_{q(o\mid\pi)}[-\log C(o)]
-I_q(s;o\mid\pi),
\]

where \(C\) is a positive normalized preference distribution and the information term uses the same coherent predictive joint distribution \(q(s,o\mid\pi)\). This formula rewards preferred outcomes and expected information about states. Whether an implementation uses this objective, a risk-plus-ambiguity equivalent, an approximation, or a different expected-free-energy convention must be checked at its admitted entry point. [Millidge, Tschantz, and Buckley](https://doi.org/10.1162/neco_a_01354) show why simply placing variational free energy in the future does not uniquely derive an exploratory objective.

The evolutionary extension then needs a reproductive functional such as

\[
w_g=\mathbb E_{\mathrm{world},\pi_g}
\left[W(\text{lifetime history},g,\theta,e)\right].
\]

The expectation, the world law, the time horizon, and the units of \(W\) matter. Discounted utility, expected offspring, survival probability, and stochastic lineage growth are different quantities. Choosing \(C\) from a reproductive payoff can create a model-specific correspondence, but it does not independently demonstrate that evolution generally installs that correspondence. An estimated preference should be tested against independent reproductive observations rather than defined from the outcome it is meant to predict.

## 4. Selection as inference: exact algebra with biological hypotheses

For frequencies \(x_i\ge0\), \(\sum_i x_i=1\), nonnegative reproductive weights \(w_i\), and positive mean \(\bar w=\sum_i x_iw_i\), pure selection is

\[
x_i^{\mathrm{sel}}=\frac{x_iw_i}{\bar w}.
\]

If \(w_i\) is proportional to the likelihood of a common observation under type \(i\), this is exactly a Bayesian update. [Harper's versioned preprint](https://arxiv.org/abs/0911.1763v3) supplies the inference-dynamics connection; [Campbell's hypothesis-and-theory article](https://www.frontiersin.org/journals/systems-neuroscience/articles/10.3389/fnsys.2016.00049/full) argues for a broader Darwinian interpretation. The algebra is stronger than a verbal analogy and weaker than the conclusion that every biological population contains an organism-like generative model. An interpretation must identify hypotheses, observations, likelihoods, and what the population distribution represents.

The fixed-weight identity

\[
\sum_i x_i^{\mathrm{sel}}w_i-\bar w
=\frac{\operatorname{Var}_x(w)}{\bar w}\ge0
\]

compares the same function immediately before and after selection. It excludes changing environments, transmission, and finite sampling. The repository's admitted Lean theorem establishes that bounded statement. It is not the whole of Fisher's fundamental theorem and does not prove monotonically increasing realized fitness across generations.

The weighted Price partition supplies complementary accounting. With descendant-associated trait means \(z_i'\),

\[
\Delta\bar z=\frac{\operatorname{Cov}_x(w,z)}{\bar w}
+\frac{\mathbb E_x[w(z'-z)]}{\bar w}.
\]

Its power is that the reproductive bookkeeping and trait-transmission component remain explicit. Its limitation is that an identity cannot determine the mechanism producing either component. [Price's recursive extension](https://doi.org/10.1111/j.1469-1809.1957.tb01874.x) supports partitions across specified groups, while [Frank's information analysis](https://doi.org/10.1111/jeb.12010) distinguishes information accumulated through selection from changes in the coordinates used to describe a population. Neither establishes a causal group effect from a covariance alone.

Mutation makes the omitted step visible. For a column-stochastic kernel, \(T_{ji}=P(g'=j\mid g=i)\), the update is \(x'=Tx^{\mathrm{sel}}\). With \(x=(1/2,1/2)\), \(w=(2,1)\), and transmission that swaps the types, selection raises mean fixed weight from \(3/2\) to \(5/3\), while selection followed by transmission yields \(4/3\). This elementary counterexample demonstrates why normalization and a selection theorem cannot certify the whole generation. The kernel's orientation and event order belong in the GNN specification and the evolutionary interface.

## 5. Information geometry organizes dynamics without supplying universal progress

On the interior of the simplex, take log-growth scores \(f_i\), learning rate \(\eta>0\), and weights \(w_i=e^{\eta f_i}\). The same normalized update solves

\[
x^+=\underset{y\in\Delta}{\operatorname{argmax}}
\left\{\eta\sum_i y_if_i-D_{\mathrm{KL}}(y\Vert x)\right\}.
\]

The Lagrange equations yield \(y_i\propto x_ie^{\eta f_i}\). This supplies a precise mirror-ascent representation for the declared score, not a biological derivation of that score. Zero prior mass restricts the feasible support; mutation can expand it. A finite score cannot reproduce a zero weight without a limit or a separately specified boundary convention.

The small-step limit is the replicator equation

\[
\dot x_i=x_i(f_i(x,t)-\bar f(x,t)).
\]

The Fisher–Shahshahani metric \(g_x(u,v)=\sum_i u_iv_i/x_i\) makes potential-game replicator dynamics a natural-gradient flow on the simplex interior. A potential requires additional structure on \(f\). [Harper](https://arxiv.org/abs/0911.1763v3) discusses Fisher information and inference dynamics; the project's imported geometric-optimization interface must retain its particular potential and metric hypotheses when used downstream.

A self-contained counterexample prevents overextension. Let

\[
A=\begin{pmatrix}0&-1&1\\1&0&-1\\-1&1&0\end{pmatrix},
\qquad f(x)=Ax.
\]

Because \(A\) is antisymmetric, \(\bar f=x^TAx=0\). For this matrix, \(\sum_i f_i=0\), so the interior replicator flow satisfies \(d\log(x_1x_2x_3)/dt=0\). Nonstationary interior trajectories cycle around the uniform equilibrium instead of converging to a unique optimum. They cannot admit a globally strictly decreasing scalar along every nonstationary orbit. This calculation is a mathematical counterexample to universal strict progress, not a claim that biological evolution always cycles.

More generally,

\[
\frac{d\bar f}{dt}=\operatorname{Var}_x(f)+\sum_i x_i\frac{d f_i}{dt},
\]

where the last derivative includes environmental and frequency-mediated changes. Keeping only the variance term changes the problem. A complete evolutionary model must either establish a potential under explicit conditions, retain nonpotential dynamics, or state which weaker quantity it measures. “Gradient-like” language is meaningful only after that choice.

## 6. Mutation, drift, and free fitness concern different probability spaces

The deterministic mutation–selection map describes expected proportions under a stipulated inheritance law. A finite Wright–Fisher population of fixed positive size \(N\) instead samples \(n'\mid x\sim\operatorname{Multinomial}(N,r)\), where \(r=Tx^{\mathrm{sel}}\). Conditional on the current state, \(\mathbb E[n'/N]=r\) and its covariance is \((\operatorname{diag}(r)-rr^T)/N\). The conditional mean need not be a realized trajectory. With recurrent mutation, zero count at a census need not mean irreversible extinction; without mutation, boundary states can be absorbing. These distinctions motivate the project's independent small-population count-state reference.

A free-energy representation can also live on the distribution **over population states**, rather than on type frequencies within a population. [Sella and Hirsh](https://pubmed.ncbi.nlm.nih.gov/15980155/) develop a statistical-physics analogy for a specified family of evolutionary models. [Barton and Coe](https://pubmed.ncbi.nlm.nih.gov/19348811/) derive free-fitness and entropy constructions for mutation, selection, and drift. Their stationary distributions and entropy terms do not identify an individual's recognition density with the law over repeated population realizations.

For a finite Markov transition matrix with stationary law \(\rho\), relative entropy \(D_{\mathrm{KL}}(P_t\Vert\rho)\) contracts under application of that same matrix by data processing, when the divergences are defined. This is an ensemble statement. A single realization can move to a less probable population state; contraction need not be strict for a reducible or periodic chain; and changing the kernel or reference law changes the claim. Detailed balance supplies an additional equilibrium structure, not a default property of ecological evolution.

[Mustonen and Lässig's fitness-flux theory](https://pmc.ncbi.nlm.nih.gov/articles/PMC2840135/) provides another route: examine the cumulative selective component of a population history rather than demand that its instantaneous fitness always rises. Its fluctuation relation and sign statements retain model and ensemble conditions. It should motivate a separately specified history observable, with its own sampling law, rather than be invoked as permission to call any favorable simulation “adaptive.”

## 7. Environmental information is valuable through a reproductive process

In a repeated scalar multiplicative model, \(N_{t+1}=W_tN_t\), asymptotic growth concerns averages of \(\log W_t\), subject to positivity and appropriate ergodic/integrability assumptions. Expected arithmetic growth and expected logarithmic growth can rank strategies differently. [Kelly's original information-rate paper](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x) supplies a mathematical investment precedent; translating it to organisms requires a reproduction and environmental-sharing model. [Gillespie's within-generation offspring-variance analysis](https://doi.org/10.1093/genetics/76.3.601) concerns a different source of variability from shared environmental fluctuations across time.

For structured populations the scalar summary can fail. Let \(n_t\) count phenotypic or age classes and let \(M_{e_t}\) combine class-specific reproduction and transmission. Then

\[
n_T=M_{e_{T-1}}\cdots M_{e_0}n_0,
\qquad
\lambda=\lim_{T\to\infty}\frac{1}{T}
\log\frac{\mathbf1^Tn_T}{\mathbf1^Tn_0},
\]

when the limit exists under stated conditions. Matrix order matters, and the leading growth rate is generally not obtained by averaging per-class log weights or taking the spectral radius of an averaged matrix. This is a prospective model class, not a result generated by the current scalar experiments.

[Kussell and Leibler](https://pubmed.ncbi.nlm.nih.gov/16123265/) compare environmentally responsive and spontaneous phenotype switching and relate long-term growth to environmental information. [Donaldson-Matasci, Bergstrom, and Lachmann](https://doi.org/10.1111/j.1600-0706.2009.17781.x) define cue value through achievable reproductive growth. [Rivoire and Leibler](https://arxiv.org/abs/1010.5092) show why common cues, individual noise, memory, and inheritance change information-value relations. Mutual information computed under an agent's predictive law is consequently not a universal reproductive bonus. The feasible phenotypes, environmental persistence, synchronization of signals, and sensing costs must be retained.

There are empirical comparators. [Acar and colleagues](https://doi.org/10.1038/ng.110) studied engineered yeast switching and environmental schedules. [Beaumont and colleagues](https://www.nature.com/articles/nature08504) reported the evolution of stochastic switching in experimental bacterial populations. These studies establish that non-sensing diversification deserves an explicit comparator. They do not determine which GNN controller fits a new organism. A biological test should compare responsive control, blind switching, and a mixed strategy under the same measured reproductive endpoint.

## 8. Learning changes selection without requiring inheritance of acquired parameters

The existing supervised learning study changes a likelihood model within an individual history. Its population use would require a second decision: are learned parameters reset, partially transmitted, genetically encoded, culturally copied, or reconstructed from a shared environment? These mechanisms can yield similar observed behavior but different parent-offspring predictions.

[Hinton and Nowlan's original simulation](https://www.cs.toronto.edu/~hinton/absps/evolution.htm) shows how lifetime plasticity can alter the evolutionary search without copying acquired settings into the genotype. It is a deliberately simplified computational example, not evidence that learning always accelerates evolution. It suggests a controlled extension here: let inherited \(g\) determine a prior or learning rate, let within-life data update \(\theta\), and evaluate descendants from the resulting behavior. Transmit \(g\) through an explicit kernel while resetting \(\theta\), then compare with separately labeled partial-transmission variants.

These questions then become distinguishable. Does learning improve held-out prediction? Does its action consequence change descendants after learning cost? Does selection alter the inherited learning mechanism? A positive answer to one does not entail the others. Genetic assimilation additionally requires a specified change in inherited developmental dependence; a learned likelihood becoming accurate is insufficient. The model should retain lifetime trajectories and parentage so that genetic, developmental, and environmental contributions remain separately inspectable.

Quantitative genetics adds its own bridge. A response equation \(\Delta\bar z=G\beta\) concerns supplied or estimated additive genetic covariance and a defined selection gradient. [Lande and Arnold](https://doi.org/10.1111/j.1558-5646.1983.tb00236.x) distinguish phenotypic selection analysis from inherited response; [Rausher](https://doi.org/10.1111/j.1558-5646.1992.tb02070.x) identifies environmental covariance as a source of bias. A genetically correlated cue-processing trait and fecundity can evolve together without the cue-processing trait causing the reproductive change attributed to it. Pedigrees, environmental replication, and intervention data are therefore part of the explanatory bridge.

## 9. Lineage sampling links reproduction to retrospective inference

A population snapshot oversamples descendants of rapidly reproducing histories. A chronological lineage, followed forward by choosing a daughter at each division, samples a different law. [Powell](https://doi.org/10.1099/00221287-15-3-492) distinguished generation-time distributions of bacteria at a census and their immediate ancestors. [Nozoe, Kussell, and Wakamoto](https://journals.plos.org/plosgenetics/article?id=10.1371/journal.pgen.1006653) use single-cell genealogical data to study selection on phenotypic histories. [Kobayashi and Sughiyama](https://doi.org/10.1103/PhysRevLett.115.238102) connect population growth, selection, and information through fluctuation relations. [Genthon and Lacoste](https://doi.org/10.1038/s41598-020-68444-x) derive the complete-tree forward and backward sampling identity used here. These distributions describe how lineages enter a sample and have a different role from the recognition density of an organism.

The distinction can be illustrated by an elementary finite-tree calculation. Start with a positive number \(N_0\) of founders, permit binary fission without death or immigration, and observe \(N_T\) terminal cells after a positive time \(T\). Each terminal cell determines a lineage history \(h\) with \(K(h)\) divisions. Uniformly choosing a founder and then a daughter at each division gives chronological path probability

\[
P_{\mathrm{chron}}(h)=N_0^{-1}2^{-K(h)}.
\]

Uniformly choosing a terminal cell instead gives \(P_{\mathrm{retro}}(h)=N_T^{-1}\). Hence

\[
\frac{P_{\mathrm{retro}}(h)}{P_{\mathrm{chron}}(h)}
=\exp\!\left(K(h)\log2-T\Lambda_T\right),
\qquad
\Lambda_T=\frac{1}{T}\log\frac{N_T}{N_0}.
\]

This is normalized reproductive reweighting of **histories**. It does not require cells to compute a posterior. The laws answer different sampling questions, even for the same completely observed tree. Taking the retrospective expectation gives the exact identity

\[
D_{\mathrm{KL}}(P_{\mathrm{retro}}\Vert P_{\mathrm{chron}})
=\mathbb E_{\mathrm{retro}}[K]\log2-T\Lambda_T\ge0.
\]

The [manuscript methods](../manuscript/sections/03e_formal_interfaces.md) and [results](../manuscript/sections/04_experimental_results.md) apply this identity to a complete binary tree with terminal depths \(1,2,2\). Following a randomly chosen daughter at each split assigns probabilities \(1/2,1/4,1/4\). A uniformly sampled descendant assigns \(1/3\) to each path. If equally frequent cohorts yield that tree and a tree of a single split with paths of depth \(1\) only, the probability of depth two is \(1/4\) for chronological sampling, \(1/3\) for a retrospective draw within a previously selected cohort, and \(2/5\) for a retrospective draw from the pooled census. Pooling weights the larger cohort by its leaf share, \(3/5\). These are exact analytical witnesses on declared trees and sampling rules.

The complete-tree identity uses finite positive support. Death, variable offspring number, unequal founder sampling and lineage-dependent tracking loss require corresponding changes to the path law. [Genthon and colleagues](https://doi.org/10.1103/PRXLife.1.013014) distinguish forward sampling over all paths from forward sampling conditional on survival. In the manuscript's survival control, conditioning the forward sample on survival restores agreement with the retrospective distribution over the surviving leaves, while the unconditional forward distribution still assigns mass to the terminated path. A data analysis would need to distinguish true termination from missed tracking. The full tree-specific identity is an analytical result here. The [formal target](../../formal/README.md) establishes the general finite reweighting and conditioning results used in the concordance.

A prospective experiment could retain full parent-daughter trees, cue histories, and action proxies, then compare a controller's predictions under each sampling law. A trait enriched among terminal cells can reflect reproductive history rather than a causal improvement in sensing. Conversely, chronological tracking can miss how selection reshapes the population distribution. Training a generative model on a sampling law and evaluating it on the other without correction creates a distribution shift that may be mistaken for biological learning.

This extension is especially useful for the current synthetic framework because parentage would connect the within-life GNN process to a measured descendant endpoint. It would permit separate estimates of prediction quality, developmental change, reproductive enrichment, and transmission. A successful behavioral model could then fail at the lineage interface in an observable way. The sampling design, retained tree, and observation process become part of the model rather than a post hoc interpretation of frequency change.

## 10. Niche construction and social levels require retained causal state

For ecological inheritance, augment the state with a persistent resource \(R_t\):

\[
R_{t+1}=H(R_t,x_t,a_t,\xi_t),\qquad
x_{t+1}=\mathcal E(x_t,R_t,a_t,\zeta_t).
\]

The innovation is the feedback: current organisms alter a state that affects later organisms. [Laland, Odling-Smee, and Feldman](https://doi.org/10.1073/pnas.96.18.10242) make resource-mediated inheritance explicit. [Bruineberg and colleagues' joint agent–environment model](https://doi.org/10.1016/j.jtbi.2018.07.002) gives a proof-of-principle active-inference niche-construction simulation. [Constant and colleagues](https://doi.org/10.1098/rsif.2017.0685) develop a broader variational interpretation of niche construction. Neither a theoretical integration nor a simulation licenses calling a fixed environmental parameter “ecological inheritance.”

If the joint process \((x_t,R_t)\) is Markov, the marginal process \(x_t\) may retain memory of omitted resource histories. A coarse model should therefore be evaluated on perturbation and relaxation predictions, not only stationary means. [Buchholz's aggregation work](https://doi.org/10.2307/3215235) motivates distinguishing exact and ordinary lumpability; [Chorin, Hald, and Kupferman's projection analysis](https://doi.org/10.1073/pnas.97.7.2968) motivates retaining memory and initial-condition effects. The project's generator-renormalization study provides an existing place to make those tests explicit.

A proposed new reproductive evolutionary individual requires a reproductive mechanism at that level; a group selection effect alone does not establish such an individual. A grouping of individuals can support a Price partition without possessing group reproduction, heritable group differences, or causal group fitness. [Hamilton's social model](https://doi.org/10.1016/0022-5193(64)90038-4) addresses specified effects on related recipients; Price's recursive accounting addresses a related but different mathematical question. A useful extension should state group formation, dispersal, within-group interaction, between-group reproduction, and transmission of group composition. Ontology terms such as agent, group, niche, and organism should record which of those structures are actually present.

## 11. Physical free energy requires physical measurements and hypotheses

Variational free energy is dimensionless when expressed in nats. Thermodynamic free energy has energy units. Their relationship, where one is derived, requires specified temperatures, measures, stochastic dynamics, and a physical interpretation. Multiplying a numerical loss by a temperature does not establish that interpretation.

[Ramstead and colleagues](https://arxiv.org/abs/2205.11543) distinguish path-tracking, mode-tracking, and mode-matching accounts of Bayesian mechanics. [Biehl, Pollock, and Kanai](https://pmc.ncbi.nlm.nih.gov/articles/PMC7997279/) give counterexamples to particular implications in earlier formulations. [Bruineberg and colleagues](https://manuelbaltieri.com/assets/pdf/EmperorMarkovBlanketsPrePublished.pdf) distinguish uses of Markov blankets in model-based inference from their proposed role in identifying real system boundaries. These are reasons to write exact hypotheses and compare competing formulations, rather than treat every FEP statement as a single unchanging theorem.

Thermodynamic replication claims deserve the same care. [England](https://arxiv.org/abs/1209.1179) derived a heat-production bound for a specified self-replication framework. [Kolchinsky](https://pubmed.ncbi.nlm.nih.gov/39311073/) challenges a universal interpretation connecting dissipation to per-capita growth and decay, emphasizing the distinction between reversal into reactants and decay into different waste products. Thus a measured reproductive rate cannot be converted into a universal dissipation estimate without a chemical reaction model and an appropriate reverse process. Neither paper establishes that the project's variational objective equals metabolic expenditure.

The prospective physical test is correspondingly concrete: identify a candidate partition; measure relevant transition statistics and currents; test conditional-independence and timescale assumptions; specify a path or state-density formulation; and evaluate predictions on interventions withheld from parameter estimation. Steady-state occupancy alone is insufficient to infer the complete dynamics. A density can coexist with circulating probability currents, and stochastic realizations need not monotonically reduce state surprisal.

## 12. A discriminating research program

The following program extends current computational work while keeping the evidential status of every component inspectable. Each row is a proposed study, not an accomplished result or a promised direction of effect.

| Question | New construction or intervention | Required comparator | Observation that could reject the proposed bridge |
|---|---|---|---|
| Does information-seeking behavior improve reproduction? | Independently vary cue reliability and sensing cost; retain offspring counts | Reward-only control and uninformed action | Better prediction or higher information gain without the claimed reproductive benefit |
| Does memory change cue value? | Generate autocorrelated environments with recorded shared and individual signals | Memory-free and blind-switching controllers | A common-cue information bound applied outside its assumptions fails |
| Can learning alter inherited inference mechanisms? | Reset learned parameters at birth while allowing learning-rate inheritance | No learning and separately labeled partial transmission | Behavioral learning succeeds but inherited response or descendant contrast does not |
| Is a fixed-fitness theorem being overextended? | Introduce transmission, frequency dependence, or environmental change | Pure selection under the same fixed score | Mean realized score declines despite the selection-only component being nonnegative |
| Does an ecological state carry predictive memory? | Manipulate a persistent resource after matched population states | A population-only reduction | Different future trajectories from the same coarse population state |
| Does a group form a reproductive evolutionary individual? | Specify group reproduction and inherited group composition | Random reassignment with matched individual payoffs | Between-group covariance disappears under controls or fails to predict group descendants |
| Does a free-fitness construction describe stochastic evolution? | Retain distributions over repeated population histories | Explicit nonreversible or time-varying kernels | Ensemble contraction or proposed sign claims fail under admitted conditions |
| Does a physical FEP description add prediction? | Measure candidate blankets, currents, and perturbation responses | An equally expressive stochastic model without the inferred constraint | The FEP-derived constraint worsens withheld prediction or its physical hypotheses fail |

Analysis should be prospective about independent replication units, training and test splits, dependence between individuals, and environmental sharing. Monte Carlo error describes simulation precision under fixed inputs; biological parameter uncertainty, structural uncertainty, and transport to new environments require separate treatment. [Morris, White, and Crowther](https://doi.org/10.1002/sim.8086) provide a useful simulation-study design framework. A narrow Monte Carlo interval cannot compensate for an unidentified reproductive bridge.

For formal development, promising bounded targets are kernel-preservation of normalization, expected finite-population moments, composition of selection with inheritance, and counterexamples to extending fixed-weight monotonicity. Stronger targets—long-run random-matrix growth, causal inheritance identification, physical blanket existence, or a universal evolutionary free-energy law—need additional mathematics and independently justified assumptions. They should remain explicit open obligations until those hypotheses and proofs exist.

## 13. A formal obligation ledger

Every extension should enter a ledger before it is described as an established correspondence. The ledger needs a mathematical statement, a source, a precise domain and support convention, the upstream interface it reuses, the downstream owner, and the evidence needed for admission. It should also distinguish equivalence of formulas from equality of biological interpretations. A statement can be correct algebra and still have an unsupported empirical identification.

| Candidate obligation | Minimal hypotheses to expose | What its proof would establish | What would remain open |
|---|---|---|---|
| Transmission preserves a finite law | Nonnegative column-stochastic kernel and normalized input | Validity of the composed population distribution | Whether that kernel describes biological inheritance |
| Selection is Bayes conditioning | Common observed outcome, likelihood weights, positive evidence | Equality of normalized operators | Whether reproductive weights are those likelihoods |
| Wright–Fisher moments | Fixed population size and the specified multinomial law | Conditional expectation and covariance | Census suitability, offspring dependence, environmental variation |
| Mirror-ascent representation | Positive prior support, finite scores, positive step size | Equality of an optimization solution and exponential reweighting | Biological identification of scores and update timescale |
| Population-state entropy contraction | A fixed stochastic kernel with its stationary law | An ensemble relative-entropy inequality | Strictness, single-path progress, changing environments |
| Chronological–retrospective tree identity | Recorded finite binary tree, no death, declared sampling | Exact history reweighting and a KL identity | Missing lineages, variable offspring, causal trait effects |
| Ecological coarse closure | A declared joint kernel and a tested aggregation condition | Predictive Markov closure under that condition | Whether the retained biological variables satisfy it |

The negative controls should target the tempting overextension. A transmission kernel can reverse fixed-weight gain; nonpotential selection can cycle; hidden resources can give different futures from the same coarse frequency; a model can predict observations while assigning the wrong reproductive payoff. Such counterexamples delimit theorem scope and are useful research outputs. They should not be disguised as failed attempts to prove a preferred universal conclusion.

For Lean, the admitted upstream source, compiler, Mathlib revision, theorem inventory, and axiom audit must travel together. For numerical checks, retained inputs, seeds, arrays, and execution owners must travel together. For an empirical interpretation, sampling, interventions, and inherited carriers must travel together. Connecting these records would make a stronger synthesis reviewable: a reader could move from a biological claim to its model, assumptions, implementation, proof obligation, and source without treating a kind of evidence as a substitute for another.

## 14. Source access and reuse

The established manuscript registry remains the authority for its pre-existing bibliographic records and their earlier inspection qualifications. This note consulted primary publisher, author, arXiv, PubMed, and Crossref records. Metadata responses for Campbell, Kussell–Leibler, Beaumont and colleagues, Mustonen–Lässig, Sella–Hirsh, Barton–Coe, England, Kolchinsky, Bruineberg and colleagues, Constant and colleagues, Nozoe and colleagues, and Kobayashi–Sughiyama are retained outside the repository. Crossref confirms deposited identity, not scientific conclusions.

The full-text passages inspected include Hinton–Nowlan's author-hosted article, the target-article distinction in Bruineberg and colleagues, Nozoe and colleagues' introduction and sampling motivation, and the accessible Friston and Biehl articles. Biological and thermodynamic comparisons for which only publisher, preprint, or PubMed abstracts were inspected are used at that level: Kussell–Leibler, Beaumont and colleagues, Sella–Hirsh, Barton–Coe, England, and Kolchinsky. Some full-text requests returned access checks, redirects, or unavailable files; no successful retrieval is inferred from a search result. The machine-readable records in [the central reference registry](../../config/references.json) preserve these conservative access labels.

This note's sources enter the central manuscript registry together with manuscript uses that support their stated claim scopes. The repository's native all-references-cited gate should remain enabled. DOI identity, model import, numerical execution, proof checking, ontology concordance, and empirical support remain separate records of evidence.


## 15. Recent mechanisms and evidence that sharpen the synthesis

### Inference can be a selective task without being a universal evolutionary ontology

[Csillag and colleagues](https://doi.org/10.1016/j.jtbi.2024.112032) construct a computational route from collective Bayesian estimation to Darwinian dynamics among representational units. Information transmission, replication fidelity and finite sampling do the explanatory work. Their proposed neural and prebiotic applications remain hypotheses. This suggests a useful extension here: represent the transmission channel and observation model separately, compare deterministic filtering with a finite particle population, and measure the error introduced by each approximation. Merely renaming a genotype a hypothesis would not reproduce their mechanism.

The distinction also changes the interpretation of evolution's target. Selection of collectives for inference performance is a stipulated reproductive criterion; it is not evidence that every population is selected to compute a posterior. Conversely, a particle-filter interpretation can organize a specified replicator–mutator algorithm without giving its biological carrier the representational commitments of an organism. Model construction, inferential performance, inherited information and reproductive success should have separate observables.

### Cellular learning requires mechanism and transmission controls

[Eckert and colleagues](https://doi.org/10.1016/j.cub.2024.10.041) show that plausible biochemical network motifs can generate the established single-stimulus hallmarks of habituation. Feedback, memory-variable reversal and timescale separation supply a concrete mechanism. A decreasing response alone therefore does not identify an explicit Bayesian algorithm, and a within-lifetime memory mechanism does not specify inheritance. Repeated-stimulus, recovery and frequency-sensitive controls can distinguish this kind of mechanism from an inherited sensor model.

[Knafo, Casacuberta and Ruiz-Trillo](https://doi.org/10.1103/5p5z-t8qy) pair a learning-agent model with predictive cue-stress conditioning in the unicellular holozoan *Capsaspora owczarzaki*. Their reported survival contrast provides a recent biological comparator for the project's prospective cue interventions. It does not, from the inspected abstract and metadata, identify an inherited parameter channel. A study testing our bridge would retain parentage, cue contingency, resetting at reproduction and held-out environmental schedules, rather than equating conditioning with genetic assimilation. The study's linked data and software are an opportunity for independent reanalysis; none is imported as local data in this synthesis.

### The environmental clock can be an evolutionary variable

[Lee, Flack and Krakauer](https://doi.org/10.1098/rspb.2024.1606) relate memory duration and environmental persistence through an explicit learning-cost model. Their game-theoretic niche construction can stabilize a resource environment under monopolizable benefits and destabilize a shared one. These conditional regimes suggest that resource access belongs in the causal state, alongside resource abundance and renewal. The resource-context GNN model here states a within-lifetime prediction; it does not yet close a population-coupled ecological feedback loop. A stronger implementation would compare resource trajectories, learning costs and descendants under interventions on access as well as cue quality.

### State, parameter and model-structure information are distinct

[Friston and colleagues' published active-reasoning study](https://doi.org/10.1038/s41467-026-77209-5) uses information about competing model structures and Bayesian model reduction to guide selective observations. It assumes a categorical world model and a constrained family of possible rules; it does not demonstrate unconstrained discovery from raw data or a biological reproduction mechanism. This distinction prevents the inherited-controller model from being described as structural epistemic evolution merely because a state-information term is present. A future comparison should hold the reproductive map fixed while separately ablating state information, parameter learning and explicit model-family selection.

[Sweeney, Ruiz-Serra and Harré](https://doi.org/10.3390/e28010001) provide a recent structured review of conditional correspondences with decision theory, resource rationality, information theory and control. Its discrete-time scope excludes broader continuous-time FEP, physical boundary identification, parameter novelty and precision updating. A correspondence table should therefore state the chosen objective, belief family, action prior and information constraints before asserting equivalence. Neither a shared optimization form nor a software import supplies the missing biological interpretation.

### Collective models and physical costs remain separate bridges

[Waade and colleagues](https://doi.org/10.3390/e27020143) simulate a collective bandit setting and estimate an emergent group-level model under specified boundary assumptions. Their methodology makes the relation between individual and aggregate generative models an inference problem. It does not identify group reproduction or causal group fitness. The relevant comparison here is predictive: can a proposed aggregate model predict interventions and held-out collective behavior, and do reproductive observations independently support an evolutionary individual at that scale?

[Fields, Goldstein and Sandved-Smith](https://doi.org/10.3390/e26080622) explicitly distinguish thermodynamic resources from variational free energy and develop a constrained physical account. It supplies a proposed physical interface, not a conversion factor from this project's dimensionless objective to metabolic cost. A future energetic model needs measured fuel, work and waste flows, an identified physical partition and the assumptions connecting those flows to computation. This remains compatible with retaining critiques of universal replication–dissipation claims and with treating information accounting as a separate result.

The recent papers suggest discriminating comparisons: biochemical memory versus inherited model parameters; private versus shared ecological resources; state information versus structural information; and predictive group models versus independently measured group reproduction. These comparisons extend the research program. They are not additional empirical results of the local finite model.

## 16. Current software citations and reproducible currency

The admitted source commits are frozen in the source and concordance registries ([upstream](../../config/upstream_sources.json), [ontology](../../config/ontology_concordance.json), [renderer](../../config/template_source.json)), and later movement of a branch cannot silently change the admitted methods. [Current upstream citations](../reproduction/current-upstream-citations.md) tabulates each resource's admitted identity, its version-specific archive and concept DOIs, and the credit for the numerical stack. A version label alone is insufficient because a branch may contain post-release changes, and a current citation cannot substitute for current execution evidence: source, model, numerical and formal checks are rerun whenever an admitted revision or dependency changes.
