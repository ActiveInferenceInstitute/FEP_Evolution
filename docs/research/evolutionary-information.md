# Selection information, variational reweighting, and transmission

This note gives an executable connection between finite selection and
information theory, together with controls for claims the connection does not
support. The implementation is [evolutionary_information.py](../../src/synthesis/evolutionary_information.py).
Its tests use rational examples, independently computed descendant means,
random stochastic channels, and counterexamples rather than fitted biological
parameters. The broader [synthesis](fep-active-inference-evolution-synthesis.md)
develops the scholarship and research questions.

## Exact domain and derivation

Let an ancestral type law be \(p_i\geq0\), \(\sum_i p_i=1\). Supply **finite**
log reproductive weights \(\ell_i\), so \(w_i=\exp\ell_i>0\). The finite carrier
and finite weights imply a positive finite normalizer mathematically. Evaluate
the log normalizer numerically using log-sum-exp:

\[
\log Z=\log\sum_i p_i e^{\ell_i},\qquad
q_i=p_i e^{\ell_i-\log Z}.
\]

On the positive support of \(q\),
\(\log(q_i/p_i)=\ell_i-\log Z\). Consequently,

\[
D_{\rm KL}(q\Vert p)=\mathbb E_q[\ell]-\log Z.
\]

For any candidate law \(r\ll p\), define a dimensionless functional
\(\mathcal F_\ell(r)=D_{\rm KL}(r\Vert p)-\mathbb E_r[\ell]\). Substitution gives

\[
\mathcal F_\ell(r)+\log Z=D_{\rm KL}(r\Vert q)\geq0.
\]

Thus the reweighted law minimizes this **specified finite variational
functional**. It need not be an organism's recognition density. The log weights
need not be a likelihood of observations, and \(Z\) is a reproductive normalizer
until a probabilistic observation model justifies an evidence interpretation.
The information is in nats. No temperature, energy unit, heat bath, or
thermodynamic work is supplied by these formulas.

Harper's [replicator/inference analysis](https://arxiv.org/abs/0911.1763)
and Frank's [selection-information analysis](https://doi.org/10.1111/jeb.12010)
motivate this bridge. The displayed finite identities follow directly from the
definitions above; their executable implementation is a downstream derivation,
not a claim that either source empirically validates this project.

Replacing every \(\ell_i\) by \(\ell_i+c\) leaves \(q\), its entropy, and
\(D_{\rm KL}(q\Vert p)\) unchanged, while \(\log Z\) increases by \(c\).
This scale invariance explains why relative selection cannot identify an
absolute offspring scale. Zero ancestral support remains zero. The API
deliberately rejects infinite log weights; extinction through a zero multiplier
is available in the existing general log-update interface but falls outside
this finite-log accounting contract.

## Information loss through a shared transmission channel

Let \(K_{ji}\) be a destination-by-source column-stochastic kernel. It may be
rectangular: descendant categories need not equal ancestral categories. Apply
the **same** channel to the ancestral and selected laws:

\[
p'_j=\sum_i K_{ji}p_i,\quad q'_j=\sum_i K_{ji}q_i,\qquad
D_{\rm KL}(q'\Vert p')\leq D_{\rm KL}(q\Vert p).
\]

The inequality follows by applying the log-sum inequality within each
destination and summing. A channel with identical columns erases this
selection contrast entirely. Identity transmission preserves it. Comparing
\(Kq\) with \(p\) instead of \(Kp\) changes the reference law and is not this
data-processing statement. Nor does the inequality imply that mutation always
reduces adaptation or lowers a biological trait: it concerns distinguishability
of laws passed through a common channel.

Finite log weights are centered on the positive ancestral support before
normalization. This preserves a neutral update even under a very large common
offset. The absolute normalizer and absolute mean log weight can round away
their difference; identity residuals and candidate gaps use separately retained
centered coordinates. Supported log-weight spreads that cannot be represented
after subtraction are explicitly refused. Extreme weights assigned to absent
ancestral types cannot destabilize an update.

The transmission report also refuses a numerically lost reference support:
if a transmitted selected mass is positive while its transmitted ancestral
reference rounds to zero, it reports an unavailable calculation instead of
an infinite divergence that would contradict the exact support relation.

The implementation retains small negative floating-point residuals instead of
silently clipping them to manufacture a passing inequality. Random-channel
tests use a declared numerical tolerance. Mathematical KL is infinite when
the first law has unsupported mass; this follows the existing numerical
probability contract. In contrast, the imported Lean `finiteKL` has totalized
real division and does not encode extended-real support mismatch. The
finite-log selection/candidate-gap identities and sparse output-channel
conditional remainder are not proved in Lean. The
joint-law theorem is narrower: under a strictly positive ancestral reference
and shared channel, retaining ancestry and output preserves the selection
KL contrast. It uses the actual upstream finite joint chain rule; it does not
establish the marginal contraction or sparse equality criterion. See the
explicit hypotheses and open obligations in [formal/README.md](../../formal/README.md).

## Stochastic transmission and the Price identity

Give ancestral trait \(z_i\), descendant trait \(y_j\), and conditional
descendant mean \(\bar y_i=\sum_j K_{ji}y_j\). Then

\[
\mathbb E_{Kq}[y]-\mathbb E_p[z]
=\frac{\operatorname{Cov}_p(w,z)}{\bar w}
+\frac{\mathbb E_p[w(\bar y-z)]}{\bar w},
\qquad \bar w=\mathbb E_p[w]>0.
\]

The Python implementation computes \(K^\mathsf T y\) and passes it to the
existing weighted Price accounting. The Lean target constructs descendants
with the imported `FEP.FiniteKernel.predictive` and includes the expectation law
for distinct finite carriers. Its `selection_mutation_price_general` declaration
also supplies independently specified ancestral and descendant traits, matching
the rectangular-carrier Price statement above. The same-carrier mutation identity
remains a specialization. The extended target prints individual axiom reports.
The fresh compiler and negative-control receipt records the admitted results for
the configured upstream revision.
These declarations use actual canonical `fep_formal` imports. The Python matrix
convention and Lean kernel argument convention are spelled out in the formal guide. This is an identity given the supplied map; a small residual
does not estimate causal selection, inheritance, or an empirical effect.
See [Price's primary paper](https://doi.org/10.1038/227520a0).

The `selection_mutation_changed_evaluation` theorem separates selection,
transmission under the original reproductive weight, and the descendant mean
change of evaluation function. The evaluations share a carrier and require
commensurable biological units. The selection variance term is nonnegative;
the transmission and changed-evaluation terms need not be. Supplying a different
evaluation does not derive the environment process or assign a causal source
to that change.

Further declarations retain the compositional structure of this accounting.
Successive fixed selections equal selection by the product of their weights
when the initial and product means are positive. Successive normalized
transmission kernels propagate observables in reverse evaluation order, on
possibly different finite carriers. A sufficient potential-monotonicity theorem
additionally requires nonnegative selection covariance and row-wise expected
potential at least the parental value. Those assumptions cannot be inferred
merely from a channel being normalized.

## Actual model-level inference and output bridges

The extended target reuses upstream active-inference definitions in proofs,
not only in signature checks. The actual `ActiveInference.predictedState`,
its likelihood, and a positive-evidence outcome determine a likelihood-selected
law. `likelihood_selection_attains_vfe` and
`likelihood_selection_unique_vfe` connect that law to the actual upstream
posterior-form VFE bound and its equality condition. The upstream VFE definition
uses totalized real `finiteKL`: positive evidence suffices for these statements,
even when the posterior is sparse. Conventional logarithmic or extended-real
VFE interpretations additionally require recognition to be absolutely continuous
with respect to the posterior.

`policy_posterior_eq_selection` identifies the actual model's posterior policy
law with reweighting of its actual policy prior by exponential negative-EFE
weights. It requires upstream `FullSupport`, which supplies the interpretation
of its EFE formula. The algebraic identity allows any real precision; ordinary
behavioral nonnegative precision is a separate modeling restriction. This is
not the hypothetical reproductive-policy alignment theorem: equality of the
full scaled action odds remains an analytical criterion.

`infer_select_act_expected_output` then integrates an independently supplied
action–state output over the actual upstream infer-select-act joint, using its
consistent action interface. This equals the posterior-policy average of output
under each model-predicted state law. It is an arithmetic **agent-model**
expectation. Cue conditioning requires explicitly providing a cue-updated
initial law, and offspring interpretation requires a nonnegative supplied map.
Action and state may be dependent. Neither world-model calibration, expected
log offspring, long-run growth, nor reproductive optimality follows.

These declarations belong to the downstream target compiled against freshly
built project imports at the admitted `fep_formal` revision with axiom controls;
the declaration count and inventory come from the formal receipt for the exact
source cut. Each source cut requires its own fresh project-closure and
integrated-source receipt.
The [formal crosswalk](../reproduction/formal-synthesis-crosswalk.md) lists each declaration
and separates these proofs from the remaining analytical obligations.

## Controls that limit broad evolutionary optimization claims

1. **Entropy can increase during selection.** Starting from
   \(p=(0.9,0.1)\) and weights \((1,9)\) produces \(q=(0.5,0.5)\).
   The selection KL is positive while Shannon entropy increases. Information
   gain is not synonymous with declining population entropy.
2. **Mutation can reverse a fixed-fitness gain.** With \(p=(1/2,1/2)\),
   \(w=(2,1)\), selection raises mean fixed fitness from \(3/2\) to
   \(5/3\). A deterministic type swap then lowers it to \(4/3\).
   The Price selection contribution is \(1/6\), transmission is \(-1/3\),
   and net change is \(-1/6\). No fixed-fitness monotonicity theorem applies
   to the composition without further hypotheses.
3. **Underflow must not fabricate infinite variational gaps.** With
   equally frequent types and log weights \((-1000,0)\), a selected mass
   rounds to zero in `float64`. The log-space candidate gap remains finite and
   correctly equals \(1000\) nats for the first point mass.
4. **A controller objective does not set reproduction.** The
   [GNN resource-context model](../../models/evolution_environment.md) specifies
   perception and action predictions. A separate
   [audit configuration](../../config/synthesis_audit.json) supplies offspring
   multipliers and action costs. The audit compares epistemic and preference-only
   controllers under the same physical tables. Its synthetic result cannot
   determine whether either strategy succeeds in an organism or a changing
   ecological population.

## Repository interfaces and reproduction

The controller model is parsed through the existing hash-admitted imports from
[Generalized_Notation_Notation](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation).
Its posterior and action scores are actually executed by that upstream's
semantic runner. [fep_formal](https://github.com/ActiveInferenceInstitute/fep_formal)
owns the imported formal foundations; this project owns its downstream
selection–transmission theorems. The numerical KL and variational-gap identities
for finite-log selection, candidate gaps, and sparse output-channel loss remain
separately tested numerical methods, with their Lean obligations open. The
extended target also uses actual imported model-level recognition, policy,
and infer-select-act constructions under the hypotheses stated above.
[cognitive](https://github.com/ActiveInferenceInstitute/cognitive) and
[Active_Inference_Ontology](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology)
provide source-bound vocabulary concordances, with mapping strength and
interpretive limits recorded explicitly.

Run the bounded audit with this project's frozen environment and every
admitted source root, writing to a new directory:

```sh
uv run --frozen --no-sync python -m scripts.run_synthesis_audit \
  --gnn-root "$GNN_ROOT" --formal-root "$FEP_FORMAL_ROOT" \
  --cognitive-root "$COGNITIVE_ROOT" \
  --ontology-root "$ACTIVE_INFERENCE_ONTOLOGY_ROOT" \
  --output-dir "$FEP_OUTPUT_DIR/audit"
```

The audit records exact source hashes, actual native operation counts,
configuration, numerical controls, and ontology validation. It writes a fresh
directory and refuses an occupied output. It is a bounded audit of these
interfaces, distinct from the full manuscript reproduction and formal runner.
Use `scripts/run_lean_build.py` for actual theorem/axiom checking and
`scripts.reproduce` for the existing whole-manuscript pipeline.
