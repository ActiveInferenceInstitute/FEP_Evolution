# Analytical contribution and evidence scope

The manuscript leads with analytical concordance and conditional generalization from established quantitative biology into explicit FEP and active-inference models. Classical nonlinear, stochastic, and multiscale models remain the process foundations and comparison cases. The source order is controlled by [the manuscript manifest](../../config/manuscript_order.json).

## Contribution and source ownership

| Relation | Analytical result | Source owners |
|---|---|---|
| Selection and inference | Recover normalized conditioning when reproductive weights are proportional to likelihoods for the same supported observation | [Evolution.lean](../../formal/Evolution.lean), [formal crosswalk](../reproduction/formal-synthesis-crosswalk.md) |
| Inheritance and trait change | Keep selection, transmission, distinct trait carriers, and the additional conditions for genetic response explicit | [analytical Results](../manuscript/sections/07_formal_analysis.md), [biological Methods](../manuscript/sections/03a_biological_settings.md) |
| Agent and reproductive objectives | Compare complete policy odds and separately specified world reproductive values; do not identify EFE with offspring production | [formal assumptions](../manuscript/sections/21_formal_assumptions.md), [evolutionary information methods](evolutionary-information.md) |
| Information and dynamics | Separate equality in a common-channel information comparison from closure of a predictive coarse state | [evolutionary information](../../src/synthesis/evolutionary_information.py), [generator methods](methods/dynamical-renormalization.md) |
| Ecological state | Compose private inference, joint action, persistent resource, reproduction, and inherited types in an augmented state | [ecosystem Methods](../manuscript/sections/03c_ecosystem_methods.md), [ecosystem implementation](../../src/synthesis/ecosystem.py) |
| Operator representation | Recover the authored classical state channel on an explicit diagonal restriction, separately from a chosen noncommuting protocol | [operator Methods](../manuscript/sections/03d_operator_methods.md), [operator witness](../../src/synthesis/operator_witness.py) |

The Methods classify exact identities, conditional recovery/embedding, process-model generalization, and prospective empirical use. Approximation claims additionally state their regime and error target. The audited Lean inventory covers selected finite identities. Its new covariance and projection results require their stated normalized laws and moment assumptions. In particular, a sample-average covariance statement with zero cross terms cannot replace the exact mixture-of-binomials kernel in a shared environment. The source-bound gate records admitted declarations separately from numerical checks.

## Role of computation

Executable examples instantiate the interfaces and recover patterns under known synthetic laws. Exact count-state laws check population sampling; supplied Gaussian constructions check inherited responses; generated sequences support synthetic parameter adaptation and conditional held-out prediction; selected generators and operator identities provide independent finite references. Detailed baseline sensitivity, uncertainty, planning, and learning plots are retained in the results supplement rather than leading the main Results.

The only measured data are public mouse patch-foraging records (Webb et al.), used for a behavioral comparison of leaving rules; they carry no inheritance, reproduction, fitness or neural information, and all other arrays are synthetic. Further empirical use requires a justified observation model, actual data, identifiable parameters, training/test separation, and reproductive or intervention predictions appropriate to the proposed mechanism. The concordance and executable examples supply a research interface for those applications. They do not convert a synthetic recovery score into empirical biological evidence.

## Scholarly qualification

The [reference registry](../../config/references.json) retains primary-source ownership, access qualifications, claim scopes, and limitations. The analytical synthesis combines those established results through the explicitly defined model maps; it is not attributed wholesale to any single cited source. [The scholarship ledger](scholarship/systems-biology-scholarship.md) and [classical concordance](classical-fep-concordance.md) retain the domain-specific context and requirements.
