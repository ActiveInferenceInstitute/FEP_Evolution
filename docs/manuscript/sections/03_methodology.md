## Bayesian conditioning, reproductive selection, and variational free energy

The starting operation is normalized reweighting on a specified carrier. For a Bayesian reading, the weights must be the likelihoods of a declared observation, up to a common scale. The variational reading compares candidate state laws to a reference under a specified score and support. We use those relations to link selected classical and generative laws at the precise step where the relevant quantities agree.

### Physical cues and agent predictions on a shared state carrier

Inherited types are indexed by {{sym.g}}, hidden states by {{sym.s}}, observations by {{sym.o}}, and actions by {{sym.a}}. State probabilities are nonnegative normalized column vectors. Observation and transition matrices for these discrete models are column stochastic. Logarithms are natural and information is measured in nats.

The physical world supplies an initial law {{sym.rho}}, an observation kernel {{sym.world_A}}, and a transition kernel {{sym.world_B}}. Each inherited agent type specifies beliefs {{sym.A}}, {{sym.B}}, and {{sym.D}}, together with strictly positive outcome preferences {{sym.C}}. Raw utilities {{sym.utility}} give the normalized preference law. Physical and agent kernels are supplied as distinct laws, even when an experimental setting matches their entries. We use the discrete active-inference convention for conditioning, variational free energy, and action scoring [@friston2017] [@dacosta2020] [@fepformal2026]. The inference supplement gives the full equations and their domains.

### Reproductive weights as likelihoods in the selection–posterior identity

First consider a population at the ancestral census. Selection reweights each ancestor type by a declared relative contribution. \autoref{tbl:weight-definitions} states which quantity plays that role in each study, because the phrase expected reproductive output applies literally only to the arithmetic bridge.

| Study | Weight entering selection | Abundance |
|:----------------------|:------------------------------------------|:----------------------|
| Arithmetic bridge | Expected offspring output of the type | Relative only |
| Baseline trajectories | Exponential of expected log payoff net of action cost | Relative only |
| Finite populations | The same geometric weight, followed by multinomial sampling of a fixed census | Fixed census |
| Shared-resource pair | Realized parent weights normalized within each event, then averaged over events | Fixed census |
| Phenotype switching | Offspring matrices applied along a shared environmental history | Propagated |

: The quantity that reweights ancestors in each study, and whether the model law propagates absolute abundance. {#tbl:weight-definitions}

{{eq.selection}}

The same normalized law is the posterior when the weights are proportional to likelihoods for a single observation on occupied ancestral support, the proportionality factor is positive and common to all types, and the evidence is positive [@harper2010]. To evaluate the correspondence biologically, the observation and its likelihood must be supplied by the sampling design. An observed fixation event, for example, uses its continuation probability as a likelihood under a declared demographic kernel.

For a fixed policy, the agent's predicted state law and the likelihood of a supported observation define a posterior. When selection uses that likelihood as its weight, it recovers the law that minimizes the specified finite variational free energy.

{{eq.formal_vfe_selection}}

An impossible observation has no posterior. The displayed finite identity uses the divergence convention and hypotheses stated in the formal supplement. Ordinary Kullback–Leibler divergence is infinite when a candidate recognition law assigns positive probability to a state of zero posterior mass. Agreement with the finite formula consequently requires the corresponding support condition, which is automatic for a fully supported posterior [@kullback1951].

### From policy scores to observable actions and reproductive output

Across policies, the generative prediction determines a preference cost and a contribution from information about hidden states. In the stated finite model, normalized reweighting of the policy prior by exponential expected-free-energy weights gives the policy posterior under its full-support assumptions.

{{eq.formal_policy_selection}}

The baseline comparison scores actions at finite nonnegative precision. The preference-only arm removes the information contribution from the same predicted state-outcome law, isolating its role in action selection. The information contribution refers to statistical dependence under that joint law [@millidge2021]. Converting utilities to normalized log preferences changes the action scores by a common additive constant and leaves policy odds invariant. The output of this step is a law over policies, followed by a law over the actions they emit.

The action emitted under each policy must have the same model transition as the policy-conditioned state prediction. Their joint distribution then determines the expected value of an externally supplied action–state output.

{{eq.formal_action_output}}

This is an average under the agent's predictive law. Conditioning on a cue requires replacing the model's initial state law with its posterior for that cue. A nonnegative output can represent arithmetic offspring expectation. Expected log growth instead scores logarithms of positive outputs. Equating an agent-predicted output with realized physical reproduction requires agreement of the relevant predictive and world laws. The payoff and inheritance mechanisms supply the corresponding measurements in a biological use.

### Selection information retained by an output readout

When the same strictly positive output channel is attached to a selected law and an ancestral law and the joint retains ancestry, the ancestral relative entropy is preserved in the joint law. A sufficient readout can retain that information after ancestry is discarded. Equation {{eqref.transmission_information_loss}} states the information loss for the output-only comparison, with its own support and equality conditions [@csiszar1975] [@blackwell1953].

### Controls that separate cue accuracy from reproduction and inheritance

The baseline inherits the agent's likelihood model. The matched, uninformative, and reversed sensory types share transitions, preferences, and agent priors. The uninformative type has a uniform likelihood, and the reversed type interchanges the hidden-state columns of the matched likelihood; the configuration supplement prints all {{types.count}} matrices. This design fixes the lifetime prior and varies the inherited likelihood, whereas models in which selection acts on prior-using strategies ask how the prior itself could evolve [@ramirez2017]. Deterministic trajectories span {{study.generations}} generations. Finite-population trajectories use {{study.replicates}} independent populations of baseline size {{study.population_size}}. The neutral arm assigns equal reproductive weights. Other comparisons vary mutation over {{study.mutation_grid}}, population size over {{study.population_grid}}, and action cost over {{study.cost_points}} settings up to {{study.cost_max}}.

The sensory reliability sweep uses {{study.reliability_points}} settings and changes the physical observation law together with the inherited cue model. The fixed-world comparison uses {{study.belief_points}} settings to mix each agent likelihood with an uninformative one while preserving the physical kernels, agent priors, preferences, and reproductive map. A fixed-behavior payoff intervention then changes the reproductive map while preserving the cue and action law. These contrasts identify different routes from information to inherited change within the specified model. Their empirical analogues require measurements of physical cues, action, stage-specific reproduction, and parent–offspring assignment.
