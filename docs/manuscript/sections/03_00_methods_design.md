{{document.synthesis_break}}

# Methods for linking classical laws to generative dynamics

## Study design from biological units to testable predictions

We begin with a classical quantitative law and specify the observable it predicts. We then introduce a generative process with explicit assumptions about what exists in the world, what an organism observes, how it acts, and how its actions affect the next biological census. We recover the classical prediction by a stated map or restriction before using the extended model to derive new consequences. A data-driven state representation can suggest what to retain, while predictive closure and the observation law determine which coarse predictions remain justified.

\autoref{fig:methods-evidence-flow} follows a population interval from physical state and perception to transmission and the next census, separating the evidence required at each link.

![Scientific construction and comparison across scales. Physical states generate cues, and an agent model maps those cues to beliefs and actions. The executed action affects the physical world, which supplies offspring output and the transmission law. Repeated censuses support whole-cohort, event-conditioned, and coarse predictions. Each claim is compared with the evidence appropriate to it. Red traces the physical process from cue production to reproduction, blue traces the controller, its beliefs, and its selected action, and green identifies the {{methods.readouts}} readouts used to check predictions.](figures/methods-evidence-flow.pdf){#fig:methods-evidence-flow}

### Biological units, time scale, and observable

For each comparison we specify the carrier, meaning the set of biological states on which the law is defined. It can be an ancestral type, measured phenotype, age class, census count, or trajectory through a shared environment. We state which probabilities or expected counts are normalized, whether a census total is fixed, and which carrier an observation can distinguish. We choose the clock to match the prediction. A cue and action belong to a lifetime episode, reproduction to a census interval, and a coarse transition to a declared physical lag. Their ordering matters when an action changes a resource before reproduction or a fixed endpoint weights earlier paths.

### Physical world, controller, and descendant production as composed kernels

The world specifies how cues arise and how states change under an executed action. The agent's generative model supplies its own cue likelihood and expected transitions. Conditioning updates its beliefs, and the resulting action law determines which actions enter the physical process. The biological quantities needed to evaluate those actions are then specified separately. The offspring map assigns reproductive output to the realized episode or census state. The transmission law assigns descendant types or traits to parental contributors. This order makes perceptual accuracy, choice, mean offspring output, and inherited change separately measurable.

When a classical relation acts on a different carrier, we state which law is mapped. For instance, a behavioral phenotype can supply a reproductive weight through a specified world and offspring map. The Price identity then applies to the parental law and assigned descendants. An environmental history can instead index correlated offspring draws. Averaging histories before drawing descendants changes the dependence unless the history-specific laws meet the assumptions of that reduction.

### Census process, selection step, and coarse readout

An observed sample can consist of every starting cohort, descendants drawn from a pooled census, or only trajectories reaching a declared endpoint. The probability of inclusion is the evidence for that observation. For a fixation deadline or continued survival, backward continuation probabilities weight earlier states. Conditioning gives the composition of eligible paths. The fraction of starting cohorts that become eligible remains a separate prediction. A zero inclusion probability leaves the corresponding conditional law undefined.

Reduction begins with a declared aggregation of states and a rule for representing unresolved states within each retained class. We test whether the reduced dynamics predict the aggregate of the fine dynamics for the relevant initial laws and times. We also test whether the retained state distinguishes the event used for conditioning. A reduction can preserve the aggregate transition and combine outcomes with different likelihoods. The renormalization and first-passage comparisons therefore examine the evidence of the endpoint and the state law given that endpoint. When a reduced law is approximate, we specify the retained variables, clock, initial-law domain, and error measure.

### Evidence standard for each analytical claim

| Claim | Construction | Evidence |
|---|---|---|
| Exact identity | Define the carriers, operations, and support of the equality | Derivation and, for selected propositions, a checked formal proof |
| Classical recovery | Give the map or parameter restriction that recovers the baseline | Equality of mapped laws or observables under the declared conditions |
| Generative extension | Supply valid kernels and separate action, reproduction, and inheritance assumptions | A consequence that distinguishes the candidate mechanism from a control |
| Measured behavioral records | Public records, a fixed extraction rule, descriptive candidate rules and session-held-out scoring | Held-out log loss and calibration rank the rules on these decisions. No inheritance, reproduction or fitness is measured, and the ranking does not show which rule the animals compute |
| Empirical identification | Define the measurement law, target quantity, and proposed intervention | Observations or experiments that discriminate the specified candidate models |

Independent finite laws, Gaussian calculations, event records, and operator identities provide reference comparisons for the synthetic examples. These comparisons test the behavior of a supplied model and expose failures of proposed objective alignment, inference, or closure. The formal supplement separates the statements that have been proved from the remaining analytical derivations, and the methods for each domain state their allowed biological interpretations. Estimates for a real system would require data for the proposed measurement law and conditions that make the parameters or predictions identifiable.

### Sampling units and uncertainty in population-frequency comparisons

We organize the comparison by its purpose, generating mechanism, method, estimand, and performance measure [@morris2019]. The generating mechanism specifies the synthetic world, reproduction and transmission. The estimand states whether the comparison concerns endpoint frequency, a paired reproductive contrast, a conditional score, or reduced-state prediction. Exact finite laws supply reference values where available. The replicate unit is a simulated population for the baseline comparisons. An environmental history, paired cohort, or conditioned trajectory has its own sampling rule in the corresponding domain.

The stochastic estimand for a fixed setting is the mean terminal type frequency across independent simulated populations. The distribution of realized terminal frequencies measures variation between those populations. For a replicate quantity {{sym.sample}}, Monte Carlo standard error estimates the numerical uncertainty of its sample mean.

{{eq.mcse}}

We report percentile bootstrap intervals for the mean using {{study.bootstrap_draws}} resamples and nominal coverage {{study.confidence}}. Resampling whole replicate rows preserves dependence among type coordinates [@efron1979]. The empirical central quantiles describe dispersion across simulated populations. These uncertainty summaries are conditional on the declared generating process.

The expected-free-energy and preference-only arms share the same uniforms for each corresponding replicate, generation, and offspring draw. This preserves each arm's marginal sampling law and gives a within-row contrast. We bootstrap the paired differences by resampling whole rows.

{{eq.paired_effect}}

Runs at different population sizes draw from separate streams and are compared as unpaired ensembles. The supplemental design and numerical summaries report the complete settings and benchmarks. The [reproduction supplement](#computational-reproduction) records the corresponding computational procedures.
