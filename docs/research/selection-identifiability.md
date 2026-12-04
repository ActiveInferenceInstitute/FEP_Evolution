# Selection scale, support and biological identification

Observing a normalized population change is not observing absolute reproductive productivity. This note states the analytical boundary; the Bayesian-selection domain of the Discussion carries the same point in a single paragraph, with no further equation, runtime result or formal declaration.

## Exact finite consequence

The implemented and formal selection operator uses nonnegative ancestral weights and a positive ancestral mean. Multiplying every weight by the same positive constant multiplies numerator and denominator equally, leaving the selected law unchanged. With the ancestral law and selected law known exactly, the selected-to-ancestral mass ratio therefore specifies relative weights where ancestral mass is positive. The common output scale remains free. Where ancestral mass is zero, selection returns zero regardless of that type's otherwise admissible weight, so this observation supplies no weight for that absent type.

Arithmetic offspring maps proportional to each other can give the same selected frequencies while producing different expected abundances before any stated density regulation. A measured abundance prediction must therefore identify its reproductive census and output scale. The inference interpretation additionally needs an actual likelihood for a common observation. Reweighting alone supplies neither that observation mechanism nor an absolute offspring unit.

If only the descendant law after transmission is observed, it cannot be substituted for the selected ancestor law in this identification. Transmission may be many-to-one, stochastic, or introduce previously absent types. Its kernel and observation model require their own evidence. Finite empirical sampling also adds estimation uncertainty; the exact-known-laws statement is an analytical identification boundary, not an estimator or a claim of causal identification from frequency data.

## Primary source and local ownership

[Harper's arXiv primary text](https://arxiv.org/pdf/0911.1763v3), cited as `harper2010`, supplies the shared normalized operator through its Bayes and discrete-replicator normalizations and the formal dictionary on the printed pages that the registry locator gives. The support and scale interpretation above is an explicit consequence of that operator; it is not attributed as a causal-identifiability theorem in the source. No broader claim about all replicator flows, universal fitness optimization or an empirical biological mechanism is imported. The Fisher statistics record in the registry keeps its own access qualification and is not used to attribute this boundary.

The local owners are [formal/Evolution.lean](../../formal/Evolution.lean), where `Evolution.selection` requires nonnegative weights and positive mean and `Evolution.selection_scale_invariant` proves invariance under a common positive scale using the imported `FiniteLaw` definitions, and [selection.py](../../src/synthesis/selection.py) with [the inherited-response assumptions](../manuscript/sections/03a_biological_settings.md) for the separate reproduction and transmission interpretation. The support restriction follows directly from the selection mass definition. Theorem admission for a given source cut belongs to its fresh compiler and axiom receipt.

## Precision identifiability

The same discipline applies to the policy precision of a softmax controller. The log odds of the second action are precision times the sum of a scaled utility contrast and a known information contrast, so a design that varies only the utility contrast or only the information contrast cannot separate precision from the utility contrast. [precision_identifiability.py](../../src/synthesis/precision_identifiability.py) computes the per-trial Fisher information for precision and the utility contrast under equally weighted conditions and reports its determinant and smallest eigenvalue for each design. No data are simulated or fitted; the table in the Discussion shows which crossings of payoff scale and information contrast separate the parameters.
