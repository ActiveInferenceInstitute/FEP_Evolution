# Classical biology, inference, ecology, and operator-level concordance

Classical mathematical biology includes nonlinear feedback, stochastic events,
spatial structure, multiscale descriptions, and history dependence. Here
"classical" distinguishes its state and probability structures from physical
quantum models; it does not mean linear, deterministic, or scientifically
obsolete. The purpose of a concordance is to identify a shared mathematical
object and its domain, not to rename every biological law as free-energy
minimization.

The [formal crosswalk](../reproduction/formal-synthesis-crosswalk.md) records the checked
interfaces and their scope. The target includes finite conditional covariance,
batch moments, selection normal equations and stochastic output integration.
Each source cut requires fresh compilation and an axiom receipt. Numerical population,
renormalization, controller, and operator witnesses have their own execution
and source receipts. The general augmented-memory ecosystem kernel remains a
prospective extension beyond the bounded resource-and-count witness.

## Reading the correspondence matrix

An **identity** follows from definitions and declared hypotheses. A **model
assumption** selects a constitutive law, objective, distribution, or causal
structure. An **approximation** additionally needs a regime and error check.
An **empirical hypothesis** connects the mathematical variables to measured
organisms or mechanisms. A single row can contain more than a single category.

| Biological domain and carrier | Classical mathematical statement | Precise concordance and its type | Extra hypotheses and discriminating boundary |
|---|---|---|---|
| Reaction concentrations and elementary reaction fluxes | \(\dot c=S v(c,u)\); mass-action rates are specified monomials in reactant concentrations | Stoichiometric conservation follows from left-null vectors of \(S\). The rate law is a kinetic model assumption, not a posterior-update identity. | Well-mixed reaction conventions, units, reservoirs, and transport must be specified. A fitted inference model must still predict concentration and flux perturbations. Complex-balance Lyapunov conclusions apply to a restricted kinetic class, not every oscillating biochemical network. |
| Metabolic fluxes | \(Sv=0\), flux bounds, and a chosen optimization objective | Flux balance is a steady-state feasibility and optimization model. Feasibility is distinct from choosing maximal biomass or another objective. | A steady-state or separation-of-timescales assumption and independently defensible bounds are needed. Multiple optimal fluxes, measured uptake/secretion, and transient departures test the model. Minimizing a variational objective does not establish metabolic optimality. |
| Abundances and relative frequencies | If \(\dot n_i=n_i f_i\) and \(N>0\), then \(\dot p_i=p_i(f_i-\bar f)\) for \(p_i=n_i/N\) | Replicator normalization is an exact change of coordinates for the stated abundance law, even when rates depend nonlinearly on abundance or environment. | Per-capita net growth can be negative; discrete reproductive weights must instead be nonnegative. Mutation, immigration, density regulation, or class structure require their own flow terms. Abundance and frequency measurements distinguish demographic mechanisms hidden by normalization. |
| Discrete selection and transmission | \(p'=K\operatorname{Sel}(p,w)\) | This is an identity for the declared reproductive map. It equals Bayes conditioning when the weights are proportional to likelihoods for a supported observation. | Positive mean reproductive output and normalized transmission are required. Likelihood meaning and causal inheritance must be supplied. Mutating descendants need not improve the same fixed weight function. |
| Parent and descendant traits | Price covariance plus assigned transmission contribution | Exact accounting with specified parental weights, descendant traits, and ancestry map. It can use different finite parent and descendant carriers. | Trait units must be commensurable. A covariance is not a causal effect; group, genetic, or cultural interpretations require specified reproductive units and transmission. Missing genealogies and environmental confounding test those interpretations. |
| Phenotypic regression and genetic response | Regression can give \(S=P\beta\); a genetic response \(\Delta\bar a=G\beta\) requires more | The regression normal equations are an identity for a specified projection. The inherited response adds an inheritance model and genetic residual-orthogonality assumptions. | Phenotypic residual orthogonality does not imply genetic residual orthogonality. Singular covariance, changing covariance, nonadditive effects, and common environments limit extrapolation. Parent-offspring and common-environment designs are distinct from fitting phenotypic fitness associations. |
| Finite population count laws | A Wright–Fisher or Moran transition kernel defines random descendant counts | The deterministic mutation-selection map can be a single-step conditional mean. It is generally not the multi-generation mean trajectory of the random process. | In general, \(\mathbb E[\operatorname{Sel}(P,w)]\ne\operatorname{Sel}(\mathbb E[P],w)\). Census rules, reproductive variance, dependence, and population size matter. The exact count-chain comparison and replicate distributions test a deterministic closure. |
| Reaction events and molecular noise | A chemical master equation gives a jump-process law; concentration equations summarize another level | The master equation, diffusion approximation, and deterministic rate equation describe distinct objects. Their agreement is a scaling result, not a consequence of using a shared mean. | Propensity laws, copy numbers, volume scaling, and separation of timescales govern approximation quality. Rare events, switching, and finite-copy fluctuations can survive a good mean fit. See the source-qualified stochastic-kinetics literature in the scholarship ledger. |
| Ecological games and shared resources | Rates and payoffs depend on population composition, resources, and actions | Frequency dependence changes the function being evaluated. A joint organism-resource state can be Markov even when the organism-only projection has memory. | Cycles and circulation are compatible with classical dynamics. A global potential or common group objective requires separate conditions. Resource renewal, depletion, and intervention histories test whether independently reset episodes are an adequate approximation. |
| Local dynamical response | A smooth nonlinear vector field admits a Jacobian expansion about a chosen operating point | Linear response is a local approximation to a nonlinear law, not a classification of the underlying biology as linear. | The expansion needs differentiability, a sufficiently small perturbation, and the relevant tangent/conservation constraints. Stability of the local Jacobian does not prove global attraction or resilience to large perturbations. |
| Aggregation and renormalization | Generator intertwinings can produce exact coarse dynamics; projection can retain memory | Exact lumpability is a closure condition. A fitted coarse generator or matching stationary distribution is an approximation unless the required intertwining holds. | Initial lifting, retained variables, clock, and memory matter. Withheld-time relaxation and changed initial conditions discriminate closure from a descriptive fit. A coarse label does not create a new evolutionary individual. |
| Variational state inference | Posterior divergence plus surprisal gives the finite VFE identity on supported laws | A mathematical inference identity once prior, likelihood, observation, and recognition carrier are specified. | An organism's molecular or behavioral variables must be mapped to those objects. Positive evidence and support semantics matter. Posterior accuracy can be tested separately from reproductive success. |
| Expected free energy and action selection | A specified predictive law gives risk-plus-ambiguity and pragmatic-minus-information decompositions | The decomposition is conditional algebra; selecting its action objective and precision is a process-model assumption. | Preferences, priors, policy horizons, and belief-world mismatch constrain the claim. The existing complete-Gibbs-odds criterion tests an asserted reproductive alignment more strongly than agreement on a preferred action. |
| Selection information and coarse channels | Exponential reweighting yields a supported variational gap; a common channel contracts divergence | These are finite probability identities. The implementation tests their numerical versions; their support-sensitive logarithmic extensions remain outside the admitted Lean target. | An unsupported candidate, finite-precision support loss, or applying a channel to only a single law changes the statement. Conditional KL loss distinguishes a sufficient coarse readout from information erasure. |
| Physical thermodynamics | Energetic and entropy balances use physical reservoirs, currents, temperatures, and units | Physical free energy, dimensionless statistical divergence, and an agent's EFE are different quantities unless an explicit physical construction relates them. | Local detailed balance or another justified thermodynamic model, actual boundary conditions, and measured dissipation are needed. A decreasing information functional does not measure heat production. |

The kinetic and flux distinctions are grounded in the original
[Horn–Jackson](https://doi.org/10.1007/BF00251225) and
[Varma–Palsson](https://doi.org/10.1038/nbt1094-994) contributions. The publisher
summaries were inspected; full-text access was unavailable for those papers.
Existing source-qualified Price, Lande, Wright–Fisher, Moran, lumpability,
memory-projection, and thermodynamic references support the corresponding
domains. The table's cross-domain implications are this project's explicit
model analysis, not new claims attributed to those papers.

## A local Jacobian does not replace nonlinear biology

For a vector field of class \(C^2\), \(\dot x=f(x,u)\),
choose an equilibrium \(f(x_*,u_*)=0\). Taylor expansion gives

\[
\dot{\delta x}=J_*\delta x+B_*\delta u+
O\big((\|\delta x\|+\|\delta u\|)^2\big),\qquad
J_*=D_xf(x_*,u_*),\quad B_*=D_uf(x_*,u_*).
\]

The derivative is taken with respect to a perturbation under a fixed modeling
protocol. Along a changing reference trajectory, its coefficients are
generally time dependent. For a simplex or stoichiometrically constrained
state, stability must be assessed on the admissible tangent space; a conserved
total can create neutral directions in the ambient Jacobian. This local
expansion supplies neither a global error bound nor a global basin of
attraction. Classical nonlinear and stochastic models can therefore be
necessary comparators even when a local linear approximation is useful.

## From isolated agents to a shared resource world

A minimal ecological extension should retain a resource, each organism's
physical state, and each agent's internal memory in an augmented state
\(\xi\). Let \(\mathsf O\) supply joint cues, \(\varpi_\nu\) local
policies, and \(\mathsf T\) the joint physical and memory transition. A
possible normalized kernel is

\[
\mathsf K(\xi'\mid\xi)=
\sum_{\mathbf o,\mathbf a}\mathsf O(\mathbf o\mid\xi)
\prod_{\nu=1}^{2}\varpi_\nu(a_\nu\mid\mathfrak m_\nu,o_\nu)
\mathsf T(\xi'\mid\xi,\mathbf o,\mathbf a).
\]

The resource is inside the state updated by \(\mathsf T\), rather than a
context label that is independently reset for every organism. The observation
kernel may correlate the agents' cues. The product of policies assumes
conditionally independent action randomizations given the augmented state and
joint cues; common randomness or coordination must instead be represented by
a shared latent variable or a joint policy. Memory updates and normalization
must be explicit before this defines a Markov model.

The finite displayed construction requires finite-memory agents or a bounded
reachable history carrier. Discretizing a continuous resource or belief state
is an additional approximation with its own error question. An exact
continuous-state extension instead requires the appropriate measurable-state
kernels and integrals; it is not covered by the current finite Lean carrier.

The equation is a general model specification. A bounded agent-and-resource
witness can test a particular specialization; it does not by itself supply a
general multiagent GNN execution interface, a new Lean theorem, or evidence
that summing individual EFEs yields a population potential. The bounded
ecological witness retains a resource between generations, resets each
individual's belief prior at a lifetime boundary, and inherits a policy-
precision type. Its exact resource-and-type-count kernel uses exchangeable
slots canonically sorted by type. It compares action-coupled and
action-independent world transitions and a neutral-reproduction control.
These declared finite closure conditions do not provide inherited belief
memory, partner modeling, or biophysical ecosystem dynamics. Extensions should
keep GNN as the model and
execution owner, specify birth and inheritance separately, and compare shared
resources with matched resource-reset controls. Resource renewal, depletion,
cue sharing, and partner replacement provide interventions that discriminate
ecological coupling from independent episode aggregation. Retaining the
resource can also test whether apparent organism-level memory is caused by
an omitted environmental state.

## Polycomputing as a concrete experimental question

[Bongard and Levin](https://doi.org/10.3390/biomimetics8010110) propose that a
substrate can support several useful computations accessed by different
observers. This is an author-owned conceptual framework, not an alternative
probability law. A testable application must specify readouts, input
transformations, useful tasks, and interventions that differentially preserve
or disrupt those tasks. Merely measuring correlated observables or applying
several descriptions to the same trajectory does not establish distinct
computational functions. The current GNN and population outputs are multiple
modeled readouts; their existence alone is not an empirical demonstration of
biological polycomputing.

## Classical diagonal channels and noncommuting measurements

A classical hidden-state law \(D\) can be embedded as
\(\varrho_D=\operatorname{diag}(D)\). For a fixed authored GNN action let
\(K_{s's}=B(s'\mid s,a)\), and define

\[
L_{s's}=\sqrt{K_{s's}}\lvert s'\rangle\langle s\rvert,
\qquad \sum_{s',s}L_{s's}^\dagger L_{s's}=I,
\qquad \Phi_K(\varrho_D)=\operatorname{diag}(KD).
\]

The last identity follows by multiplying the matrix units; column stochasticity
gives the middle identity. This particular completely positive, trace-preserving
map discards off-diagonal input entries and reproduces the classical channel
on diagonal states. It is an explicit embedding, not a physical quantum
simulation of an organism or a proof of computational advantage. The bounded
operator witness uses the actual GNN state-transition array as its source.
Here the diagonal limit is a restriction to a commuting representation; it is
not a derived small-Planck-constant or decoherence limit for a biological system.
The general theory of completely positive dynamical semigroups has its own
assumptions; the [Lindblad generator result](https://doi.org/10.1007/BF01608499)
does not make every discrete construction an identified biological mechanism.

For an operator-order control, prepare \(\varrho_0=\lvert0\rangle\langle0\rvert\)
and use projective Z and X measurements. With Z outcomes indexing rows and X
outcomes indexing columns in each table,

\[
\begin{aligned}
P_{Z\to X}(z,x)&=\operatorname{tr}(P^X_xP^Z_z\varrho_0P^Z_zP^X_x),
&\mathbf P_{Z\to X}&=\begin{pmatrix}1/2&1/2\\0&0\end{pmatrix},\\
P_{X\to Z}(z,x)&=\operatorname{tr}(P^Z_zP^X_x\varrho_0P^X_xP^Z_z),
&\mathbf P_{X\to Z}&=\frac14\begin{pmatrix}1&1\\1&1\end{pmatrix}.
\end{aligned}
\]

The measurement protocols disturb the state differently. Noncommutation
permits order effects but does not force them for every initial state. This
finite NumPy operator calculation is not a quantum-device experiment.
The chosen probe state is independent of the GNN prior used for the preceding
classical-channel embedding. Order
effects alone do not distinguish physical quantum dynamics from classical
history-dependent or disturbance-sensitive models: the operator witness
retains a classical stored-bit rival in which reading a single axis returns the
stored bit and the other axis emits a fair bit and resets the stored bit, and
this rival reproduces each order table. The primary
[question-order study](https://doi.org/10.1073/pnas.1407756111) concerns an
effective quantum-probability model of judgments and explicitly separates that
modeling question from whether a brain is a quantum computer.

## Quantum-related horizons, with separate admission requirements

| Horizon | Required mathematical or physical objects | What the current work does and does not establish |
|---|---|---|
| Physical quantum biology | A measured quantum-sensitive molecular process, appropriate state preparation and readout, environmental coupling, and a causal link to biological function | Cryptochrome photochemistry has an in-vitro magnetic-sensitivity comparator. That does not identify a quantum controller, an inherited quantum generative model, or the whole animal's navigation mechanism. |
| Effective quantum probability | Density operators, effects or instruments, a composition/update rule, and predictions that discriminate specified classical alternatives | Operator-order examples illustrate a different model structure. Complex amplitudes or order effects do not alone identify a physical quantum substrate. |
| Quantum computing | An algorithm, quantum hardware or an explicit simulator, noise assumptions, output accuracy, and a resource-accounting comparison | The present operator arithmetic runs classically. No hardware quantum execution or demonstrated speedup is claimed. |
| Post-quantum frameworks | Either a specified generalized operational probability theory, or a precisely named quantum-resistant cryptographic construction | Generalized probability theory is a mathematical research domain; post-quantum cryptography concerns security against quantum adversaries. Neither is evidence for a post-quantum biological mechanism. |

The bounded physical comparator is the original
[cryptochrome experiment](https://doi.org/10.1038/s41586-021-03618-9), inspected
at abstract and bibliographic level. Hardware constraints are addressed by
[Preskill's quantum-computing perspective](https://doi.org/10.22331/q-2018-08-06-79),
used as a dated conceptual reference, not as a current hardware survey.
[Barrett's operational framework](https://doi.org/10.1103/PhysRevA.75.032304)
includes classical, quantum, and other mathematical theories without asserting
that the latter occur in biology. The official
[ML-KEM standard](https://doi.org/10.6028/NIST.FIPS.203) specifies cryptographic
algorithms; it supplies no biological inference or quantum-physics claim.

The empirical path is consequently specific: compare classical nonlinear and
stochastic models first; identify a measurable failure under declared
observation/update assumptions; specify an additional operator or physical
mechanism; and test its held-out predictions and interventions. A broader
mathematical vocabulary expands the models available for testing without
expanding the present theorem inventory or retrospectively changing what the
synthetic studies measured.
