## Classical stochastic channels, operator embeddings, and measurement order

### The diagonal embedding recovers the classical channel on its restriction

The diagonal operator construction gives a different kind of recovery. Equation {{eqref.diagonal_CPTP_limit}} embeds an authored column-stochastic state channel into a completely positive trace-preserving map without changing its diagonal predictions. It supplies an exact classical subcase of a broader state language. The separate sequential-measurement protocol in Equation {{eqref.measurement_order}} uses noncommuting projectors and a separately prepared state; it is not an inferred property of the ecological model. Physical quantum biology, effective operator probability, and quantum computation require distinct model and empirical commitments [@lindblad1976] [@wang2014questionorder] [@xu2021cryptochrome].

The representational recovery retains the authored state channel and its probability law on the diagonal restriction. The separate projector protocol instead adds a declared order-sensitive intervention. These are different constructions: the first preserves a classical transport calculation, while the second tests a specified operator update law and does not establish a physical quantum mechanism in the biological examples.

### Numerical checks confirm the embedding and expose order dependence in a separate probe

The diagonal embedding extends the classical probability representation used in the concordance while retaining the stipulated state-transition law. This finite linear-algebra witness compares the same state prediction and prior-to-prediction relative entropy in each representation.

The {{operator.dimension}}-state authored GNN channel satisfied Kraus completeness with maximum error {{operator.kraus_completeness_error}}, diagonal transport equality with error {{operator.diagonal_transport_error}}, and trace preservation with error {{operator.trace_preservation_error}}. The relative entropy from the authored prior to its transported state law was {{operator.diagonal_kl}}, and its discrepancy from the directly computed operator expression was {{operator.diagonal_kl_error}}. These values demonstrate recovery of the classical calculation on the stated support.

The separate projective probe recovers order dependence for a specified instrument protocol. The maximum difference between the order-reversed joint tables on common outcome axes was {{operator.measurement_order_max_difference}}; the projector commutator had Frobenius norm {{operator.projector_commutator_frobenius}}. The initial state, operators, joint tables, and consistency checks are retained alongside the classical channel embedding. An explicit classical rival reproduces the order tables. Store a bit, initially zero. Reading the retained axis returns the bit unchanged. Reading the other axis emits a fair bit and independently resets the stored bit to a fair draw. Enumerating the orders gives tables that match the projective calculation with maximum error {{operator.classical_rival_order_error}}. The rival addresses exactly the tested protocols, so these order tables alone do not discriminate an operator update from classical disturbance.

\autoref{fig:operator-classical-boundary} places the recovered classical prediction beside the separate order-dependent measurement probe, using common outcome axes for the latter.

![Classical transport and order-dependent measurements on finite states. A shows the authored transition matrix and B shows the transported diagonal state. C and D show the joint probabilities for the sequential measurements on the same labeled outcome axes. A shared grayscale key maps darker cells to higher probabilities.](figures/operator-classical-boundary.pdf){#fig:operator-classical-boundary}

Together, the calculations separate classical recovery in a commuting representation from order dependence under chosen interventions. They supply a bounded concordance of formalisms; establishing biological use of the additional operator structure would require independent evidence about a physical substrate and its interventions.
