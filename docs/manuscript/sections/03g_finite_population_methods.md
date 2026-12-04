## Wright–Fisher sampling, genetic drift, and fixation in finite populations

The demographic mechanism is simultaneous replacement in a fixed-size haploid population. Selection and transmission first determine a conditional descendant law; multinomial reproductive sampling then produces a random count state. Adding inference-sensitive behavior upstream changes the supplied reproductive weights, while leaving this classical sampling law explicit. The benchmark compares the implemented sampler against a separately enumerated finite Markov chain rather than treating a deterministic frequency trajectory as its multigeneration expectation.

### Declared count process and independent finite-state law

The count-state validation below concerns the supplied Wright–Fisher process. It does not independently validate the choice of reproductive summary that supplies that process with weights.

For a small declared population, all admissible count states are enumerated. Selection and transmission supply descendant probabilities; the full multinomial coefficient then defines an ancestor-to-descendant transition law:

{{eq.finite_population}}

The count-state transition matrix is stored by ancestor row and descendant column, whereas the transmission kernel {{sym.M}} remains descendant by ancestor. The exact census kernels of the ecological study are printed with next-census states as rows and current-census states as columns, so their columns sum to one; the row-stochastic count chain {{sym.chain_kernel}} uses the transposed orientation. Enumeration is bounded before matrix allocation. Impossible transitions retain zero mass, and transition rows are checked without probability flooring or silent renormalization. Here, exact refers to enumerating the finite process rather than estimating its law by sampling; probabilities and moments still use floating-point arithmetic.

For {{ecosystem.types}} types, write {{sym.focal_parent_probability}} for the conditional probability of focal type in a single descendant draw at ancestral count {{sym.ancestral_count}}. Independent draws conditional on the supplied reproduction and transmission process give a binomial law for the next count {{sym.descendant_count}}.

{{eq.finite_binomial_census}}

Cannings's broader haploid class permits exchangeable offspring-number vectors with dependence between reproductive events [@cannings1974]. Census size and exchangeability of descendant slots alone leave the count distribution undetermined. The same conditional probability can enter a measurement model as a prediction. An allele read or phenotype classification can be conditioned on the latent count through a separate assay likelihood, after which conditioning produces a posterior on counts [@bollback2008temporal]. The classical transition then supplies a single factor of a generative inference model, and the assay supplies data for the update.

Each descendant draw contributes a vector with a single unit entry identifying its inherited type. The next frequency vector averages {{sym.population}} independent draws conditional on the current count and declared reproductive law. The covariance of a single indicator vector is its diagonal second moment minus the outer product of its mean. Averaging the independent draws gives the conditional moments in Equation {{eqref.finite_population_moments}}.

The validation population has size {{study.exact_population_size}}, starts at integer counts {{study.exact_initial_counts}}, and is propagated for {{study.exact_generations}} generations. It is a separate controlled experiment rather than a rounding of the baseline population. Its enumerated count states supply exact marginal means, covariances, endpoint-absence probabilities, and a focal-type count distribution. We compare the enumeration with {{study.exact_replicates}} independently sampled populations in the EFE arm.

For an endpoint coordinate, the exact law determines the sampling standard error of its replicate mean:

{{eq.exact_mcse}}

The standardized discrepancy is descriptive. Neither normality nor a significance-test calibration is assumed, and no acceptance threshold is selected after observing it. A deterministic coordinate has zero standard error and must match its exact value. Marginal EFE chains supply no exact paired-controller covariance; that contrast retains the separately justified paired analysis. Endpoint absence under mutation can be reversed in subsequent generations.

### Count trajectories conditioned on a fixation deadline

Fix a haploid Wright–Fisher count chain with {{ecosystem.types}} types, no mutation or migration, absorbing counts zero and {{sym.population}}, and a stated initial count. The row {{sym.chain_kernel}} gives the full distribution of the next count. Fixation by a deadline, eventual fixation and time to fixation among cases that fix are distinct quantities. Kimura treats eventual fixation probability in a diffusion setting [@kimura1962fixation]. Kimura and Ohta use them to define time to fixation conditional on eventual fixation [@kimuraohta1969fixation]. The present construction keeps the discrete census and evaluates all quantities from its finite transition matrix.

Write {{sym.fixation_deadline_probability}} for the table of probabilities of focal fixation with a specified number of generations remaining. Because the focal boundary is absorbing, fixation by that deadline is equivalent to observing count {{sym.population}} at the deadline. The single-generation-ahead count law is the predictive prior in Equation {{eqref.bayes}}. For each proposed next count the likelihood of eventual inclusion in the sample is its probability of reaching the deadline in fixation, with a horizon reduced by a single generation. The predicted chance of inclusion is the evidence. The following recursion uses the current count, the next count and a positive number of generations remaining.

{{eq.wf_fixation_conditioning}}

The recursion normalizes each conditional row whenever its evidence is positive. A zero-evidence row has no conditional law for the stipulated observation and is unreachable under the correspondingly tilted supported path law. The implementation reports that null row explicitly and accepts an arbitrary stated fallback. A zero initial mean inclusion probability instead makes the global conditional path law undefined and is refused. Along a retained trajectory the continuation factors telescope, leaving the original path probability multiplied by the terminal event indicator and divided by the initial evidence. The time-indexed transition is the finite Doob transform [@doob1957] and the census counterpart of the conditioning studied by Zhao and colleagues in discrete and diffusion settings [@zhao2013fixation] [@zhao2014conditioned]. For the eventual-fixation event, its probability solves the harmonic equation with absorbing values zero and one. Using that harmonic function in every row gives a time-homogeneous conditioned chain on positive-evidence states [@shafiey2017fixation].

At fixed starting count, the original path law and the terminal event define a variational free-energy problem with the same decomposition as Equation {{eqref.vfe}}. For a candidate path law supported by the conditional posterior, variational free energy equals the posterior relative entropy minus the log evidence. Its minimum is the surprise of the specified fixation event. This quantity describes the study's ascertainment model. A controller could affect the original count kernel through reproductive output, while the terminal inclusion rule continues to govern the separate inference on trajectories.

The executable deadline helpers retain every backward message, including the terminal indicator, without probability flooring. The eventual-fixation helper separately solves the transient linear absorption system with pure-state boundary conditions. A nonabsorbing focal boundary is refused because being fixed at the deadline would then differ from fixing by the deadline. Independent tests enumerate all count paths over short horizons for neutral and selected populations of small census sizes; they compare the tilted-initial-law product of conditional transitions with direct terminal selection and vary the null-row fallback. A separate multitype neutral chain checks multiallelic harmonic absorption.

### Parentage assignment and pair coalescence

Consider a fixed haploid offspring census with at least {{witness.haploid.slot_minimum}} slots and known assignment of each slot to a single labeled parent. For {{witness.haploid.slot_minimum}} distinct slots drawn uniformly without replacement, pair coalescence means that the slots have the same immediate parent. Counting ordered within-family pairs among all ordered distinct pairs gives the first expression below. Averaging that conditional probability over family-count realizations gives a single-generation genealogical probability [@cannings1974] [@sjodin2005effective].

{{eq.family_pair_coalescence}}

The expression for the marginal probability is a specialization. Conditional on the shared history {{sym.family_history}}, draw each offspring's parent independently from a common probability vector. Integrating over that history gives the expected conditional concentration, which equals the concentration of the history-averaged probabilities plus the sum of their variances. The overbar denotes the average over histories. Fixed independent uniform parental probabilities recover the reciprocal of the parental census. Exchangeable family profiles with dependent allocation instead use the count formula. For this comparison the census size is fixed across histories.

An inference model may alter the conditional parent probabilities through action and shared ecological history. The measurement target is parent identity, which can vary within a single recorded type. A study would link parentage to whole offspring censuses and retain cohort identities, exposures and the family counts. Repeated genotype assays of those same cohorts would help distinguish observation error from offspring allocation. The implemented type-count benchmark uses its own declared multinomial law; the family coalescence calculation is analytical.

### Replicate censuses and uncertainty in endpoint absence

The analytic examples above are complemented by {{bioensemble.config.replicates}} independent replicate populations. The microbial population size is {{bioensemble.config.microbial_population}}, the clonal-forager size is {{bioensemble.config.forager_population}}, and each quantitative-trait cohort contains {{bioensemble.config.trait_population}} individuals. The population trajectories span {{bioensemble.config.generations}} generations. Independent draws separate the biological settings and microbial control arms. All counts describe synthetic populations.

Microbial selection, selection followed by mutation, and neutral mutation each undergo binomial reproductive sampling. The initial focal count is the nearest integer to configured frequency times population size; its realized starting frequency is retained in the arrays. The forager study starts each replicate with a multinomial draw of inherited precision carriers and then applies arithmetic-offspring selection followed by multinomial replacement. These mechanisms expose variation hidden by deterministic trajectories. Their deterministic references are not exact expectations of a nonlinear finite selected process.

We additionally count absence of each type at the endpoint and report exact binomial intervals for its replicate probability. Clopper and Pearson provide historical attribution for binomial confidence limits, qualified as metadata-only access [@clopper1934]. The interpretation requires independent replicate indicators with a common setting. Endpoint absence is not irreversible extinction when mutation can reintroduce a type. It is neither an absorbing-state probability nor a time-to-extinction estimate.

Population size, the reproduction census, mutation chronology, and the independence of replicate populations determine the benchmark. Endpoint absence under recurrent mutation does not identify irreversible extinction. A diffusion approximation, an abundance process, or a Moran event process would require its own limiting argument or transition law; agreement with this finite count chain does not validate those different demographic objects.
