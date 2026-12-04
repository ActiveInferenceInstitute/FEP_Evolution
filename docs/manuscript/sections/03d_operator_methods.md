## Classical stochastic channels, operator embeddings, and measurement order

The probability comparison fixes a state channel and asks whether changing representation preserves its observable predictions. A classical diagonal restriction is distinguished from an additional measurement protocol with noncommuting operations. This makes the proposed extension testable as a correspondence between specified laws before any physical or biological interpretation is attached to the operator language.

The analytical target is recoverability across representations: the authored classical transition should be recovered exactly on a specified diagonal operator restriction. A separate noncommuting measurement protocol demonstrates an additional update structure. The numerical calculations check those finite algebraic constructions; their connection to a measured physical system would require an independently specified observation and intervention model.

### Diagonal operator embedding of the authored state channel

To define what a transition toward richer computational formalisms would mean, we construct a finite operator witness from an actual authored classical GNN state channel. A fixed action selects {{sym.state_channel}} from {{sym.B}}, and the authored hidden-state prior {{sym.D}} is embedded as a diagonal density matrix. Matrix-unit Kraus operators yield an explicit completely positive trace-preserving channel:

{{eq.diagonal_CPTP_limit}}

This is a transparent algebraic embedding of a column-stochastic classical transition. The map measures the input in the stated basis and prepares an output drawn from the stochastic channel, which makes it a finite measure-and-prepare channel and hence entanglement breaking [@horodecki2003]. It intentionally removes coherence; it is not a physical derivation of decoherence, a small-parameter limit or evidence that the modeled organisms use quantum computation. The numerical witness checks Kraus completeness, preservation of trace, equality of transported and expected diagonal states, and equality of operator relative entropy with classical state-law KL divergence on the declared full support. State probabilities are compared with state probabilities: preference probabilities over outcomes are not substituted for a hidden-state reference law.

Lindblad's characterization concerns generators of completely positive dynamical semigroups. Our discrete matrix-unit construction is checked directly and does not depend on treating every stochastic step as a uniquely specified Lindblad generator [@lindblad1976]. Quantum hardware introduces separate questions of noise, encoding, and computational benefit; those questions are not settled by representing a small classical channel as matrices [@preskill2018].

### Sequential-measurement control for order effects

A separate abstract projective example specifies a pure initial state and noncommuting measurement bases. The joint outcome tables use common outcome axes, even when measurement order is reversed:

{{eq.measurement_order}}

The calculation distinguishes a diagonal classical channel embedding from an order-sensitive operator protocol. Noncommuting projectors permit order effects for specified states and instruments; noncommutation alone does not imply that every state or observable exhibits an order effect. Classical measurement disturbance can also produce sequential dependence. Consequently this control does not identify a quantum biological mechanism, establish nonclassical contextuality, or prove a quantum computational advantage. Quantum probability models of question order and molecular studies of radical-pair magnetosensitivity address different scientific claims, which must be assessed with their own observations and interventions [@wang2014questionorder] [@xu2021cryptochrome].

Broader state spaces, quantum hardware, and cryptographic usage of the word post-quantum are separate topics. The extended synthesis supplement treats them apart from the biological argument.

The calculations retain their input state, transformation, and measurement conventions. A physical extension would require a specified substrate and interventions that discriminate the proposed operator mechanism from an adequate classical account with disturbance or memory. The numerical embedding and order-sensitive control do not supply that physical evidence.
