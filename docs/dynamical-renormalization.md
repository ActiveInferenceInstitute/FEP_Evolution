# Finite dynamical renormalization

This executable construction transforms a continuous-time Markov generator,
its couplings, state space and time unit. It is a solvable finite-state analogue
of the separation-of-scales program in [Friston et al. (2023),
Entropy](https://pmc.ncbi.nlm.nih.gov/articles/PMC10378262/). It does **not** implement
that paper's particular partitions or establish its biological interpretation.

## Transformation and exactness

Column probability vectors satisfy $\dot p=Qp$. A partition defines
$C_{ai}=1$ when microstate $i$ belongs to coarse state $a$. For a unique strictly
positive stationary law $\pi$, define

$$L_{ia}=\frac{\pi_i C_{ai}}{(C\pi)_a},\qquad CL=I,\qquad
\mathcal R_{C,a}(Q)=aCQL.$$

Here the scalar $a>0$ is the time dilation, so coarse time $\tau=t/a$.
This marginalizes hidden states under their stationary conditional law;
o probability clipping or rate normalization is performed. The output is a
conservative Markov generator. That property alone does not make its dynamics
exact. Strong lumpability $aCQ=Q'C$ is the sufficient all-initial-laws condition
for $C\exp(aQ\tau)=\exp(Q'\tau)C$.

For nested partitions, the transforms compose with aggregation $C_2C_1$,
lifting $L_1L_2$ and dilation $a_1a_2$. Stationary conditional lifts compose
exactly. Algebraic composition of projected generators does not imply exact
propagation when lumpability fails.

## What elimination discards

Put $G=aQ$, $P=LC$ and $R=I-P$. Resolving the hidden component gives

$$\dot y(\tau)=CGLy(\tau)+\int_0^\tau M(\tau-s)y(s)\,ds
+CG\exp(\tau RG)Rp(0),$$
$$M(u)=CG\exp(uRG)RGL.$$

The final forcing term vanishes for a conditionally equilibrated initial law
$p(0)=Ly(0)$. The local Markov approximation drops the convolution kernel;
`memory_kernel` evaluates that exact finite-dimensional kernel. The tests
independently recover its zero-lag value from the curvature of the projected
propagator. A nonzero semigroup defect is an observable memory witness.

A certified ceiling accompanies each evaluated forecast error. With `G = aQ`, `A = CGL` and defect `E = CG - AC`, Duhamel's formula gives `C exp(tG) - exp(tA) C` as the integral of `exp((t-s)A) E exp(sG)`. The propagators are column stochastic, so the worst pure-start total-variation error is at most `min(1, t ||E||_1 / 2)`, where the norm is the maximum absolute column sum. `GeneratorRG.propagation_error_bound` implements it, and the study fails if any evaluated error exceeds its bound. The bound is elementary and can be loose: for the Moran threshold reduction it is informative only at the shortest evaluated time. The study also records the time and pure start attaining the largest Moran error.

The worst case over pure starts is a property of the least favorable preparation. `GeneratorRG.weighted_propagation_error(time, law)` averages the same pure-start total-variation errors over a supplied initial law, and `GeneratorRG.field_law` returns the stationary conditional lift of the uniform coarse law. The study reports the preparation-weighted errors, the stationary law of the fine generator and the field law, at every configured time, with their maxima over the grid in the summary (`moran_max_stationary_weighted_tv`, `moran_max_field_weighted_tv` and the `nonlumpable_` counterparts). Each weighted error is at most the worst case. A rare pure start can disprove exact closure while contributing little to the weighted average, so the numbers are read together.

## Filter channels and initial laws

The observation channels and the initial fine laws used by the memory and
filtering controls are not configured here. They are extracted from
`models/rg_filter_channel.md` through the admitted GNN source, and the
retained `rg-memory/summary.json` binds that file's byte hash. The generators
and the block aggregation stay in this study; each generator is checked against
the extracted tables before use.

## Reproducible scenarios

`config/renormalization.json` drives `run_rg_study(load_rg_config(path))`.
Its return value supplies read-only numeric `.arrays` and serializable `.summary`.
The summary records the exact configuration hash and executed module hashes.

1. Independent binary coordinates have flip rates $(0.2,3,12)$. Eliminate
   the fastest coordinate in successive steps: $8\to4\to2$ states, dilation $2$ at each step.
   Every retained eigenvalue is rescaled by $2$ per step. The surviving nonzero
   eigenvalue is analytically $-2(0.2)(2^2)=-1.6$.
2. A reversible finite model gives hidden states unequal intergroup escape
   rates. It breaks strong lumpability while retaining valid positive rates.
   Neither generator conservation nor stationary agreement rescues its closure.
3. A Moran population chain with competing types uses count states $k=0,\ldots,N$,
   relative fecundity $e^s$, symmetric offspring mutation $\mu$, and $N$
   replacement events per unit time. A threshold partition into lower/higher
   type-A abundance is an intentionally approximate reduction. Its large
   worst-case prediction error is reported, not interpreted as successful
   biological scale separation.

At configured positive times, the maximum column total variation of
$C\exp(aQ\tau)-\exp(Q'\tau)C$ tests every pure fine-state initial distribution.
These held-out times are never used to fit the reduced generator. Separately,
$K(t+s)-K(t)K(s)$ tests the exact projected kernel
$K(t)=C\exp(aQt)L$ with $s$ a fixed fraction of $t$ (`SECOND_STEP_RATIO` in `src/synthesis/rg_study.py`).
The library bounds generator and Moran population sizes at the limits declared
in `src/synthesis/renormalization.py` and `src/synthesis/rg_study.py`, and rejects malformed partitions, nonpositive
stationary laws and invalid rates.

Run the real tests with the repository's externally bound environment:

```sh
uv run --frozen pytest tests/test_renormalization.py tests/test_rg_study.py
```

No simulation seed is needed: all laws and propagators are deterministic matrix
calculations. This implementation addresses finite generator RG; it makes no
claim about fixed-point critical exponents, nonlinear diffusion closures, or
particular-partition identification.

## Primary-source context and scope

[Moran (1958)](https://doi.org/10.1017/S0305004100033193) supplies historical
context for individual birth-death reproduction; publisher abstract and metadata
were inspected, not the complete original derivation. The event rates, mutation
convention and clock in this repository are stated above independently.
[Buchholz (1994)](https://doi.org/10.2307/3215235) distinguishes exact and
approximate Markov aggregation; the publisher abstract was inspected. The local
intertwining identity is derived and tested here rather than attributed to a
particular uninspected theorem in that article.

[Zwanzig (1961)](https://doi.org/10.1103/PhysRev.124.983) provides the historical
memory-projection connection, with access limited to the publisher abstract.
[Chorin, Hald and Kupferman (2000)](https://doi.org/10.1073/pnas.97.7.2968) was
inspected in an author-hosted published PDF: its generalized Langevin identity
separates resolved dynamics, memory and unresolved-initial-data contributions.
The local linear finite generator elimination is a specific construction, not
their nonlinear optimal-prediction implementation. Neither the citation nor
stationary conditional lifting establishes autonomous biological dynamics.
