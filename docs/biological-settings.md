# Synthetic biological settings

These reproducible examples supply biological interpretations of explicit mathematical
carriers. Parameters are illustrative, not fitted measurements or predictions about
any species. Run `uv run --frozen --no-sync python -m scripts.run_biological_settings`
to export the complete numerical ledger and NPZ arrays. Optional `--config PATH` and
`--output-dir PATH` flags change inputs and destinations. `--ensembles-config PATH`
selects a strict replicated-study design. The CLI delegates scientific logic to
`src/synthesis/biological_settings.py` and `src/synthesis/biological_ensembles.py`.

## Microbial stress tolerance

Each haploid carrier bears allele $1$ or $0$. With frequency $p$ and positive offspring
factors $w_1$ and $w_0$, mean fitness is $\bar w = p w_1 + (1-p) w_0$. Selection gives
$p_s = p w_1 / \bar w$ and the exact change
$\Delta p_{\rm selection} = p(1-p)(w_1-w_0)/\bar w$.
Forward mutation $u$ and backward mutation $v$ act **after selection**:
$p_{\rm next} = (1-u)p_s + v(1-p_s)$. The transmission component is
$-u p_s + v(1-p_s)$. Their sum is the full Price decomposition; mutation cannot be
silently absorbed into the selection term. There is no diploid dominance,
recombination, density dependence, or finite-population drift in this example.

## Plant flowering date

Phenotype $z = \mu + a + e$ has independent Gaussian additive breeding value $a$ and
environmental deviation $e$. $P = G + E$, $h^2 = G/P$, and Gaussian stabilizing fitness
is proportional to $\exp(-(z-\theta)^2/(2\omega^2))$. Completing the square yields the exact
selection differential $S = P(\theta-\mu)/(P+\omega^2)$. Under unbiased additive inheritance,
the offspring mean response is $R = h^2 S = G(\theta-\mu)/(P+\omega^2)$.
This also equals the Robertson–Price covariance Cov(a,w)/wbar.
The selection gradient β = S/P is the population-averaged relative-fitness
regression coefficient. The local derivative of log fitness at μ,
$(\theta-\mu)/\omega^2$, is generally different; substituting it is a weak-selection
approximation, not the exact nonlinear Gaussian result. Variance evolution,
assortative mating, plasticity, and genotype–environment covariance are omitted.

## Correlated foraging and reproductive allocation

Normal additive breeding values and independent normal environment have symmetric
positive-semidefinite covariance matrices G and E; P = G + E. Under exponential
fitness w(z) = exp(βᵀz), Gaussian tilting gives S = Pβ and R = Gβ exactly for
this single generation. Off-diagonal G entries permit an unselected trait to
respond. A diagonal-G counterfactual retains marginal genetic variances while
removing that correlated response. For general fitness and nonnormal carriers,
Lande's equation needs the relevant linear/additive regression assumptions;
this example does not establish it as an unrestricted nonlinear law.

## Active-inference foragers with inherited precision

A clonal genotype specifies policy precision, also used as the numerical phenotype.
The forager is the authored GNN model `models/biological_forager.md`. The
configuration names that file; its A, B, C and D tables are extracted through the
pinned GNN extractor with the same strict validation and source admission as every
other model, then scored by the native GNN posterior and action-score operators,
which enumerate cue/action/state lifetimes. The extracted tables, the file's `SHA-256`
and the table fingerprint are retained in the ledger under `forager_model`. World
dynamics, reproduction and action costs are explicit inputs in the configuration,
because they describe the environment and the bridge to fitness, not the agent.
For genotype i, arithmetic fitness is w_i = E[exp(log offspring)] from the
finite episode law. Offspring frequencies q'_i = q_i w_i / Σq_j w_j give the
exact finite trait response Δzbar = Cov_q(z,w)/wbar. Perfect clonal inheritance
sets the transmission component to zero; changing that assumption requires an
explicit transmission model.

Expected log growth E[log offspring] is exported separately. It is not the
arithmetic offspring factor used in this single-generation Price equation.
Precision changes policy, which changes experienced reproductive outcomes;
free energy is neither assigned fitness nor asserted to have the same gradient.
The examples test mathematical accounting and expose bridge assumptions. They
do not constitute biological validation of active inference.

## Verification

`uv run --frozen --no-sync python -m pytest tests/test_biological_settings.py`
checks independent Gaussian quadrature, a seeded real Gaussian population,
selection-plus-mutation accounting, finite precision-trait Price accounting,
correlation and log-growth negative controls, invalid support/covariance/
heritability inputs, and real subprocess JSON/NPZ exports.

## Repeated microbial dynamics and numerical domain

`microbial.generations` is a strict positive integer; its bounds and default are
fields of `MicrobialConfig` in `src/synthesis/biological_config.py`.
`microbial_generation` includes generation zero. `microbial_trajectory` repeats
the same selection-then-mutation recurrence with **fixed** offspring factors and
mutation rates. `microbial_selection_only_trajectory` sets the mutation rates
to zero. `microbial_neutral_trajectory` sets the fitness ratio to one while
retaining the configured mutation rates. Thus the latter is a mutation-only
counterfactual, not a frozen-frequency reference. Terminal frequencies are
included in the JSON ledger. This continuation applies only to microbial allele
frequencies; the Gaussian quantitative-trait examples remain single-generation
benchmarks and do not assume unchanged variance across repeated selection.

The library rejects nonfinite computed results and overflowing intermediate
arithmetic before returning, including when each input is individually finite.
Zero positive-semidefinite covariance, zero/unit heritability, and a trait mean
at its optimum are valid boundaries.

## Replicated finite populations and individual inheritance

The separate `config/biological_ensembles.json` controls the number of independent
replicates, the individuals per quantitative-trait cohort, the microbial and
clonal-forager populations and the number of generations. It writes `biological_ensembles.json` and a non-pickled
`biological_ensembles.npz`. Full reproduction additionally exports
`biological_populations` and `biological_mechanisms` as PNG, SVG and PDF. Every
manuscript setting and outcome is injected from this ledger.

Microbes have selection–mutation, selection-only and neutral–mutation arms with
independent spawned streams. The initial allele count is rounded to an integer;
subsequent counts are binomial Wright–Fisher draws. Forager precision carriers
begin with multinomial counts and undergo arithmetic-offspring selection and
multinomial replacement. Dashed deterministic reference curves are not exact
expectations of a nonlinear finite selected process.

Quantitative traits have Gaussian breeding values and independent environmental
deviations. Reproductive probabilities normalize Gaussian stabilizing fitness for
flowering and exponential directional fitness for life history. Each offspring
copies a selected parental breeding value and receives a fresh environmental
deviation. This is a single-generation clonal transmission experiment. It does not
simulate diploid meiosis or recombination. Full-G and diagonal-G arms share normal
draws, selection uniforms and fresh environment within replicate; paired contrast
MCSE uses the resulting within-replicate differences. Infinite-population Gaussian
targets remain reference predictions because finite normalized weighting can be
biased. Effective parent counts, reciprocal sums of squared selection
probabilities, expose weight concentration within each cohort.

## Ecological cue and reproductive-cost sensitivity

The default square grid interpolates physical and inherited observation matrices
between uniform cues and their respective likelihoods: the physical cue from the configured world table and the inherited cue from the authored model, whose B, C and D are checked unchanged at every strength. Native GNN
inference and action scoring execute at every cue strength for every precision
carrier. Additional cost penalizes the final action's realized log offspring;
behavior is held fixed across costs. This is a reproductive intervention after
action choice, not anticipatory optimization of a newly known cost. At full cue
strength and zero added cost, the surface recovers the original arithmetic-fitness
benchmark. High-minus-low precision can have either sign.

Population bands and broad trait bars show the configured central fraction of
replicates. Trait points show means with their MCSE; MCSE is not a confidence interval
for biological parameters. Mechanism panels show all individuals from the first
predeclared replicate rather than selecting a representative-looking population.
Grids, allocations, covariance dimension and precision-carrier counts have explicit
bounds; invalid and overflowing computations fail before export.
