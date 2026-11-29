{{document.synthesis_break}}

# Objective alignment, support and proof conditions

## Recognition, policy, and reproductive updates have different domains

The generative model fixes how hidden states predict observations and how actions predict later states. The agent's recognition law is a distribution on hidden states, its action policy is a distribution on actions, and the selected population law is a distribution on inherited types. These carriers and their objectives must be specified before an inference–evolution correspondence is asserted [@harper2010] [@dacosta2020].

| Layer | Inputs fixed during a comparison | Updated or evaluated object |
|---|---|---|
| State inference | Generative model, prior, and an observation with positive evidence | Recognition law on hidden states |
| Action selection | Belief, predictions, preferences, precision, and action prior | A distribution on actions |
| Episode reproduction | World laws, positive offspring factors, and finite action costs | Realized and expected log offspring |
| Population selection | Ancestral type law, weights, and transmission | Relative inherited-type frequencies |
| Population histories | An environment and population transition process | A distribution on paths or a long-run growth quantity |

The project implements the behavior-to-offspring map separately from the imported GNN policy. Its geometric bridge and arithmetic offspring expectation answer different questions. Neither makes recognition free energy, expected free energy, mean reproductive weight, and long-run log growth a single universal objective [@millidge2021] [@kelly1956] [@gillespie1974].

A prior tilted by a finite score nevertheless supplies a common variational construction: relative entropy minus expected score is minimized by the tilted law on its supported simplex. The action score, population log reproductive weight, and observation log likelihood play different roles in this construction. Zero likelihoods can remove occupied prior types in the admitted algebraic Bayes correspondence; they fall outside the strictly positive finite-log support-preservation contract. Shared Gibbs form is thus a conditional mathematical correspondence whose biological inputs remain to be supplied.

## Equality of action policies requires equality of action odds

For a cue with positive world probability and positive evidence for the agent's observation update, define the action's expected log offspring under the supplied world cue posterior and transition law. Compare the implemented uniform-prior EFE policy with a hypothetical entropy-regularized policy for that reproductive value:

{{eq.objective_alignment}}

The comparison uses finite nonnegative precisions and uniform action priors. It is a finite analytical criterion: taking policy ratios cancels their normalizers, and equality of all ratios implies equality after normalization. It compares complete action distributions, a stronger requirement than agreement on a preferred action. A nonuniform prior contributes additional log-prior odds. The world posterior used to evaluate offspring can differ from the agent's recognition law.

The hypothetical reproductive policy is introduced for comparison; it is not an additional implemented controller or an admitted Lean theorem. The supplied world law makes its action evaluation explicit, while causal identification from biological observations remains a separate task. Changing the external offspring table while holding the agent model fixed can change reproductive action values without changing native EFE scores. Such a perturbation directly tests an asserted objective identification.

## A channel preserves selection information only under a sufficiency condition

The numerical transmission calculation sends selected and ancestral laws through the same channel. Finite exponential weights preserve ancestral support, so the following conditional laws are defined at every output with positive selected mass. Factoring the corresponding joint laws by their output marginals yields:

{{eq.transmission_information_loss}}

The loss is a weighted conditional divergence. It vanishes exactly when the ancestral conditional laws agree for every selected output of positive probability. Equivalently, the selected-to-prior ratio is constant among occupied ancestors capable of generating each output. A deterministic partition can therefore lose type identity while preserving this selection contrast when log weights are constant within its occupied blocks. Identical-column transmission erases the contrast, whereas identity transmission preserves it [@frank2012].

This is an analytical refinement of the implemented divergence difference. The numerical API does not currently evaluate the conditional remainder or certify its equality condition. The imported finite-information owner proves a joint KL chain rule under a strictly positive reference law and reference kernel. The extended downstream target now uses it to preserve the selected-to-ancestor contrast when the ancestor and transmitted output are retained. Its ancestral reference and channel are strictly positive. Discarding ancestry and allowing sparse channels require additional support reasoning; the sparse marginal remainder and equality criterion remain outside this joint-preservation result.

## Each displayed equation has a stated proof status

The following crosswalk lists, for each display in a maintained display-to-theorem map, the theorem in the downstream target, the hypotheses it needs, and the divergence convention. Totalized finite divergence assigns a finite value to sparse arguments through the upstream definition. The extended-real divergence is infinite when support is violated. The sparse output-channel remainder is an analytical statement without a compiled counterpart, whereas the strictly positive joint chain-rule application is covered formally. Solver and sampling displays are numerical controls. Theorem names are read from the Lean source when the table is generated. Generation fails if a listed theorem is absent or if a display in the map lacks a row (\autoref{tbl:formal-crosswalk}). Displays outside the map have no compiled counterpart recorded here.

{{tables.formal_crosswalk}}

: Equation-to-theorem crosswalk. Theorem names are declarations in the Evolution namespace. Compiled rows name the downstream theorem, partial rows have a compiled counterpart for the named part only, analytical rows lack a compiled counterpart, and numerical rows are solver or sampling controls. {#tbl:formal-crosswalk}

## Changed fitness evaluation contributes another term

The admitted rectangular Price theorem compares independently supplied parental and descendant observables:

{{eq.rectangular_price}}

For a shared type carrier, let the later evaluation function differ from the function used for selection. Adding and subtracting the descendant expectation of the earlier function gives:

{{eq.changing_fitness_accounting}}

The contributions are fixed-function selection, transmission evaluated with that same function, and changed evaluation. Only the first has the stated nonnegative sign. The last may reflect an environmental change or a changed evaluation rule; biological attribution requires a specified mechanism and observations [@price1970] [@price1972]. Different carriers require an explicit comparison map before evaluation functions can be subtracted. These commensurability conditions are additional to the algebraic fact that the observables are real valued.

Frequency-dependent weights also change when they are evaluated at the new population. Separating environmental and frequency contributions requires a declared intermediate counterfactual evaluation; interactions can make that attribution depend on the chosen order. The total identity alone does not identify a unique causal partition.

The rectangular Price display corresponds to its downstream declaration. The changed-evaluation display is now also a named declaration in the extended target, using the existing fitness-change identity and expectation linearity. Fresh compiler admission is recorded in the formal receipt. Its same-carrier accounting does not identify the ecological process that changes the evaluation, and the unrestricted signs prevent a fixed-fitness result from becoming an unqualified improvement claim across environments.

## A proof program that reuses the existing foundations

The extended downstream theorem families cover finite expectations and variance, neutrality and scale invariance, likelihood-based Bayes correspondence, fixed-fitness selection, and total-expectation and Price accounting through normalized transmission. They now include fixed-weight selection composition, observable composition through inherited stages, changed evaluation, and a sufficient potential-monotonicity regime. The latter requires nonnegative selection covariance and row-wise expected potential at least the parental value; normalized transmission alone does not establish it. Their complete source-derived inventory and admission controls remain in the formal supplement [@fepformal2026]. The fresh-import receipt records compiler and axiom admission.

The active-inference bridges reuse actual imported definitions. Likelihood selection of the model-predicted state law attains and uniquely characterizes the posterior-form VFE bound at positive evidence. This uses upstream totalized finite KL, including sparse posteriors. Ordinary KL is finite on posterior-supported recognition laws and infinite on support violations. The actual policy posterior equals selection of its actual prior by exponential negative-EFE weights under `FullSupport`. Precision may be any real number in that formal identity, while behavioral nonnegative precision is a modeling restriction.

The actual infer-select-act joint also supplies an arithmetic expected-output factorization through the policy posterior and its consistent action-conditioned state predictions. Its action–state output map is supplied separately. Cue conditioning requires an explicitly updated initial law, and an offspring interpretation requires nonnegative output. The expectation is under the agent model, with no assumption that action and state are independent. It supplies neither a world-law identification nor expected log growth or reproductive optimality. The imported information chain rule now participates in a joint-preservation proof, while the geometric interface remains a separately qualified reference result. A generated inventory is not itself a compiler receipt.

The finite covariance extension identifies separate empirical obligations. An offspring-census approximation based on independent sampling requires negligible cross-draw covariance after conditioning on the variables available to the observer. Agreement in mean frequency alone leaves that condition untested. The Lande–Arnold normal equations require a specified phenotypic projection and residual orthogonality. A parent-to-offspring response additionally depends on heritable covariance and transmission. The admitted stochastic-output bridge computes a mean under the model's action–state law and a supplied conditional output kernel. Agreement with realized offspring requires agreement at those interfaces.

The remaining selection-information program starts by constructing the nonempty positive-support carrier. Finite exponential weights then give a positive partition and a selected law with the same support. A pointwise logarithmic ratio must be proved before converting the canonical KL integrand into the supported log-score identity. The existing upstream conversion theorem can be reused on this carrier rather than weakening its positivity hypotheses.

The candidate-gap identity can then use canonical KL nonnegativity and separation to establish minimization and uniqueness over supported candidate laws. A further channel proof must construct occupied output support and ancestral conditionals, address zero channel entries, and derive the conditional remainder and equality condition. These tasks remain outside the admitted downstream target until their exact statements are compiled and axiom audited.

Mathematical support and floating-point support are separate obligations. A real-number proof does not justify a division by a numerically vanished reference mass. Centered log coordinates, underflow controls, and explicit refusals remain part of executable verification. Extending the algebra therefore strengthens the finite model without certifying its empirical reproductive assumptions or equating information measured in nats with physical energy.
