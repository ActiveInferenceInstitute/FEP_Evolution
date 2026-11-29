# Results on classical recovery and multiscale prediction

## Analytical recoveries and the status of their evidence

### Constructions recover or are checked against classical relations under stated conditions

The central analytical result is a family of explicit correspondences that retain classical biological accounting while adding generative models, latent states, action policies, and persistent environmental state where those additions are specified. A correspondence is established by identifying its carrier, mapping its variables, and deriving the retained relation under stated assumptions. This provides a constructive route from classical quantitative biology into an FEP and active-inference description: the classical law remains available as a recovered regime, a component of the physical process, or a constraint on the extended model. The extension also makes its additional biological hypotheses visible.

| Classical relation retained | Added model structure | Recovery and status |
|---|---|---|
| Bayesian conditioning and selection | A likelihood interpretation for reproductive weights and separate action and offspring laws | Proportional likelihoods recover the posterior at positive evidence. A shared channel bounds retained selection information. |
| The Price equation | Assigned ancestry, age structure, reproductive value, and a separate transmission law | Exact selection and transmission accounting under the declared weights and ancestry kernel. Selected finite identities are checked in Lean. |
| Wright–Fisher sampling | Cue-conditioned behavior before finite replacement, with optional fixation ascertainment | The classical count law holds under the declared sampling rule. Fixation ascertainment changes earlier path probabilities. |
| Lande–Arnold selection gradients | Breeding values separated from measured traits and externally evaluated reproduction | Additive response is recovered under the stated genetic, residual, and transmission conditions. Synthetic controls test departures. |
| Kelly–Cohen log growth | Cue-driven phenotype switching through shared environmental histories | Exact enumeration and paired synthetic sampling compare the policies on finite histories. Log growth and policy value are evaluated separately. |
| Bayesian state filtering | Generative phase inference, precision adaptation, and changes to contacts | Independent finite calculations check the supplied filter. Held-out synthetic sequences test conditional prediction after adaptation. |
| Moran dynamics and Markov reduction | A declared coarse state, lifting map, clock, and retained memory | Intertwining gives exact coarse prediction. Counterexamples locate forecast, survival, and observation errors when closure fails. |
| Ecological inheritance and competing exits | Private cues, joint actions, parental sampling, and a persistent resource | A normalized joint process yields a finite census and first-exit law under the stated demographic closure. |
| Classical stochastic transport | A diagonal operator representation and separate sequential instruments | The diagonal restriction recovers the classical channel exactly. The instrument protocol gives a separate order effect. |

These outcomes extend the range of models that can be connected without treating their objectives as interchangeable. Stoichiometric conservation, reaction kinetics, and metabolic flux feasibility remain physical-process constraints that must be specified in their own variables and units [@horn1972] [@varma1994]. The finite controller construction does not derive those constitutive laws from an inference objective. Instead, the concordance identifies where a physiological process could enter the world model and which observations would be needed to connect it to an agent's generative model. The detailed classical-biology matrix retains these domain-specific requirements.

### Synthetic checks establish execution and recovery, not empirical validity

The computational studies test whether selected models can be executed, recover known generating laws, and distinguish the declared mechanisms from their controls. A discrepancy can identify a numerical error, a failure of closure, or a difference between the stipulated objectives. A contrast in a simulated world establishes executability and discriminates its modeled mechanisms under the supplied conditions.

Empirical fitting would link latent and observed quantities to a measured biological carrier, estimate the identifiable components, and test predictions on held-out observations or interventions. Assessing the reproductive and inheritance components would require measurements of the associated offspring and transmission processes. The population studies use synthetic mechanisms. The only comparison on measured behavioral records, reported under the switching setting, ranks descriptive leaving rules on public mouse patch-foraging decisions. It measures neither reproduction nor inheritance, so it does not assess these mechanisms. The *Numerical outcomes and uncertainty* supplement gives the sensitivity, uncertainty, planning, and learning results.

### Machine-checked identities and manuscript derivations have separate proof status

Machine-checked proofs use finite probability laws, conditional kernels, and active-inference definitions [@fepformal2026]. They connect selection and Price accounting to posterior, policy, and joint action–state laws. They also cover composition, changing evaluation, and conditional potential change. The *Lean sources, theorems and assumptions* supplement lists the proofs and their assumptions.

The formal VFE identities use a real-valued finite divergence with an assigned convention at zero reference mass. Positive evidence suffices for their equality statements, including sparse posteriors, in that formal carrier. The expression agrees with ordinary KL when recognition is absolutely continuous with respect to the posterior. Ordinary KL is infinite when that support condition fails. The formal policy identity permits arbitrary real precision; interpreting precision as an ordinary nonnegative behavioral parameter is a separate modeling restriction. Neither theorem identifies an EFE weight with an offspring count.

The manuscript derives the logarithmic candidate gap, the sparse-channel remainder and its equality criterion, and complete reproductive-policy alignment analytically. Machine-checked proofs establish the changed-evaluation identity and joint information preservation under a positive reference and channel. The formal result supports the proposition under its hypotheses. Biological interpretation comes from the measured or stipulated correspondence between those hypotheses and the system.

The domain results below lead with the recovered relation and its assumptions, then identify the executable witness and the observations needed for empirical use. The ordering follows the same {{domains.count}} settings as the Introduction, Methods, and Discussion. This arrangement keeps a successful synthetic check attached to the particular analytical claim it evaluates, rather than treating every retained array as evidence for a general biological objective.

## Bayesian conditioning, reproductive selection, and variational free energy

### Likelihood-proportional reproductive weights recover the Bayesian posterior

The selected ancestor law in Equation {{eqref.selection}} has exactly the Bayes normalization form when all reproductive weights are proportional to likelihoods for the same observation, with a common positive proportionality and positive evidence. This recovers a classical selection update as a conditional inference operator under an explicit interpretation of its inputs [@harper2010]. The converse biological identification needs the observation mechanism: an arbitrary positive weight vector supplies a reproductive update without identifying what an organism observes or represents.

Supported exponential reweighting provides a shared mathematical construction: relative entropy minus expected score is minimized by the tilted law, with the candidate gap given in Equation {{eqref.selection_variational_gap}}. Observation log likelihood, negative precision-weighted EFE, and log reproductive weight can each serve as a score on their appropriate supported carrier. Recognition laws, action laws, and inherited-type laws nevertheless describe different objects. This common structure explains the concordance while retaining the maps needed to connect its biological layers.

The construction belongs to the classical study of constrained probability assignment and relative-entropy projection [@jaynes1957] [@csiszar1975]. Its biological extension requires the reference law and the score to be supplied. A preference score, observed likelihood and reproductive weight can lead to the same normalized algebra while answering different statistical and biological questions.

Action evaluation adds a predictive state–outcome law, preferences, and policy precision. The supplied physical world and offspring map then determine reproduction separately. Equation {{eqref.objective_alignment}} gives a stronger alignment criterion than agreement on a preferred action: with uniform action priors and finite nonnegative precisions, the EFE policy and the hypothetical reproductive-value policy agree exactly when all scaled pairwise action-value differences agree. The criterion includes zero precision. It evaluates reproductive values under the world cue posterior, which can differ from the agent's recognition law.

An external offspring perturbation can consequently change reproductive action values while leaving the agent's EFE scores fixed. This is a discriminating consequence of the explicit interface, rather than an assumed equivalence between EFE and fitness [@millidge2021]. Similarly, the geometric and arithmetic reproductive bridges in Equation {{eqref.reproductive_bridges}} retain different aggregation meanings. Their Jensen gap identifies a condition for equality and a mechanism for disagreement; choosing the appropriate bridge still requires the reproductive census and environmental process [@kelly1956] [@gillespie1974].

The formal comparison applies this algebra to the active-inference model [@fepformal2026]. At positive evidence, likelihood selection of the predicted state law attains the variational free-energy bound, and equality identifies that posterior. With positive predicted state, outcome, and preference probabilities, exponential negative-EFE weighting of the policy prior recovers the policy posterior. An output defined separately on actions and states has an expectation under their joint law when emitted actions and model transitions agree. This last result is an arithmetic expectation under the model's supplied initial state and transitions; cue conditioning and a biological offspring interpretation require those inputs to be supplied accordingly.

Equations {{eqref.formal_vfe_selection}}, {{eqref.formal_policy_selection}}, and {{eqref.formal_action_output}} give the conditions for these identities.

### A common channel contracts selection information unless the conditional laws agree

Applying the same channel to selected and ancestral laws contracts their divergence. Equation {{eqref.transmission_information_loss}} refines that statement into a weighted conditional-divergence remainder. For finite log weights, selected and ancestral supports coincide. Information about this particular selection contrast is preserved exactly when the ancestral conditional laws agree at every occupied output. For a deterministic partition, constancy of reproductive weights within occupied blocks supplies that condition. Type identity can therefore be discarded without losing this selected-to-ancestor contrast [@frank2012].

Retaining the ancestor and transmitted output gives a complementary formal result: their joint law preserves the selected-to-ancestor KL contrast when the reference ancestor law and channel entries are strictly positive. The finite chain rule gives this equality. Discarding the ancestor is a different operation; the sparse-channel remainder and its equality criterion remain analytical refinements rather than consequences of the joint-preservation declaration. In the broader information-geometric setting, support conditions and projection hypotheses likewise carry substantive content [@csiszar1975].

### Inherited sensory models recover posterior and policy laws but have no universal advantage

Independent finite controls recover the selection/conditioning correspondence, equivalent variational-free-energy expressions, and the weighted Price partition with nontrivial transmission. Action examples additionally recover the distinction between information-sensitive and preference-only policies. These controls show agreement between independent expressions of the stated relations. Impossible evidence, invalid probability laws, unsupported parameters, and false closure claims remain explicit failures.

The following population examples then test an executable composition of those interfaces. Their event laws and offspring maps are supplied independently of the agent's action objective, so biological reproduction remains a separate modeled mechanism.

{{results.interpretation}}

Selection acts on the reproductive weights supplied by the bridge. Its trajectory therefore reports the consequence of that map, while the mutation trajectory additionally reflects continuing transmission between types. A sensory model's frequency and the reproductive value of an action objective answer different questions. Neither matched sensory beliefs nor an information-seeking term has a universal advantage across reproductive maps.

\autoref{fig:synthesis} puts the deterministic selective and mutational recursions beside the finite-population dispersion and the action-cost dependence of the reproductive contrast.

![Inherited sensory-model frequencies and sensitivity of expected log growth. Panels show selection with a neutral control, selection with mutation, finite-population trajectory dispersion, and the action-cost sweep. The baseline uses {{study.replicates}} populations of size {{study.population_size}} over {{study.generations}} generations. Shaded trajectory bands summarize variation across simulated populations and are not confidence intervals for mean growth.](figures/synthesis.pdf){#fig:synthesis}

The recovery is consequently specific: supplied likelihood weights recover the posterior operator, the generative controllers recover the declared recognition and policy laws under the stated support conditions, and the population trajectory follows its external reproductive bridge. Assessing the corresponding biological claim would require observed cues and responses plus reproductive measurements under a justified likelihood assignment. Synthetic agreement does not supply that assignment.
