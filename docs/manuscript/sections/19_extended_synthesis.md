# Supplemental evolutionary information, population histories, and ontology concordance

## Finite selection information and variational reweighting

Supply a finite log reproductive weight for each ancestral type. Normalized exponential reweighting preserves ancestral support and defines the following selection information identity. Its normalizer is reproductive until a likelihood interpretation is justified [@harper2010] [@frank2012].

{{eq.selection_information}}

For a candidate law supported by the ancestral population, the specified selection functional has a nonnegative gap from its optimum:

{{eq.selection_variational_gap}}

These dimensionless probability identities do not introduce an organism's recognition density or physical thermodynamic energy. The implementation evaluates candidate gaps in log space and tests supported, neutral, scaled, and underflow cases. Entropy can increase during selection; a positive divergence from the ancestral law does not imply declining Shannon entropy. These new numerical identities remain outside the admitted Lean theorem inventory until their logarithmic support obligations have been proved.

## Transmission, information loss, and descendant trait accounting

Passing selected and ancestral laws through the same stochastic channel contracts their divergence:

{{eq.transmission_information}}

Changing only one of those laws changes the reference and does not establish this bound. The stochastic-transmission Price identity instead accounts for a specified descendant trait map [@price1970]. For the same trait carrier its matrix representation is:

{{eq.transmission_price}}

The imported finite-kernel interface supplies the normalized expectation law. The extended downstream target includes a general Price declaration for independently specified parental and descendant traits on distinct finite carriers, matching the rectangular numerical interface. A fresh compilation and axiom receipt determines admission for the current imported revision; the generated theorem inventory alone is not proof evidence. The same-carrier formula above is a specialization. An unrestricted transmission contribution can reverse the positive fixed-fitness selection contribution. These identities do not identify causal reproduction or inheritance from observational data.

## Population histories, inference, and conditional variational descriptions

The interpretation of selection as Bayesian updating has motivated a broader Darwinian research program [@campbell2016]. Its mathematical usefulness depends on retaining the reproductive observation, likelihood interpretation, and inheritance map. Population-state free-fitness constructions address distributions over evolutionary realizations rather than an organism's recognition density [@sella2005] [@barton2009]. Fitness flux instead summarizes the selective contribution accumulated along population histories under a specified stochastic process [@mustonen2010]. These approaches extend the questions one can ask without making instantaneous fitness a universal monotone.

Structured populations and fluctuating environments sharpen the distinction between information and reproductive value. Sensing and spontaneous switching can have different advantages under different environmental statistics [@kussell2005]. Experimental evolution of bacterial switching supplies a biological comparator, rather than a calibration of the present controller [@beaumont2009]. Genealogical methods distinguish chronological sampling along lineages from retrospective sampling among descendants and explicitly separate reproductive correlation from causal trait effects [@nozoe2017]. Path-based population formulations connect such history comparisons to information and fitness fluctuation relations under their stated models [@kobayashi2015].

Ecological inheritance requires a persistent environment that organisms modify and later descendants encounter. A joint agent–environment active-inference simulation illustrates mutual adaptation [@bruineberg2018], while a variational interpretation of niche construction develops the broader evolutionary proposal [@constant2018]. The earlier fixed-world experiments do not implement ecological inheritance. The new shared-resource population explicitly carries the modified resource between generations, providing a finite synthetic example of that mechanism; it does not identify an empirical physical boundary. The distinction between using a Markov blanket in a model and identifying a real organism by that blanket remains a separate theoretical obligation [@bruineberg2022].

Physical thermodynamic claims require further hypotheses. A proposed heat-production bound for self-replication concerns a specified thermal and reverse-process construction [@england2013]. A later critique distinguishes reversal into reactants from decay into different waste products and challenges a universal relationship between dissipation and per-capita replication and decay [@kolchinsky2024]. Neither establishes an identification between this finite model's variational objective and metabolic expenditure. These sources motivate explicit extensions and discriminating observations, rather than additional biological results inferred from the present synthetic calculations.

## Shared histories and the limits of a mean-matched Wright–Fisher census

In the coupled-resource study, the native GNN controller supplies cue-conditioned action probabilities for the inherited precision types. A physical history {{sym.census_history}} records the {{ecosystem.agents}} cues, {{ecosystem.agents}} realized actions and the following resource, conditional on the current census state. Separate offspring weights determine the probability {{sym.history_parent_probability}} of a type-{{ecosystem.focal_type}} parent. The conditional law is independent Bernoulli draws with that common probability. Marginalization introduces covariance between their type indicators. The following identities give the within-history and shared-history contributions to the variance of the descendant fraction and its excess over a mean-matched independent binomial.

{{eq.shared_history_census_variance}}

The moments in \autoref{tbl:census-moments} are computed by exact history enumeration at the configured initial census. Independently, the enumerated count law gives the same marginal mean and variance. The coupled and decoupled arms retain action-dependent offspring weights. Neutralizing those weights fixes the parent probability at the initial type frequency, which removes the shared-history contribution. In this design the coupled and decoupled arms give the same marginal single-step count law at each current resource and type count. When the agents choose the same action their relative weights are equal at either resource. When their actions differ they have a single restorer, which is precisely the decoupled resource baseline. Resource feedback changes the joint resource–count law and can change later census distributions through that joint state. The single-step variance excess isolates shared action and reproduction history, and it survives removal of resource feedback.

{{ecosystem.census_moments}}

: Exact single-step census moments by arm at the configured initial census: mean type-{{ecosystem.focal_type}} parent probability, within-history variance, shared-history covariance, exact marginal variance and the variance of a mean-matched independent binomial. {#tbl:census-moments}

## Renormalization, path descriptions and the boundary of a finite analogue

A path probability, a distribution over inherited types and a coarse generator answer different questions. The published variational synthesis connects its path and evolutionary descriptions through a conditional fitness lemma [@friston2023]. The finite studies instead declare their reproduction and inheritance laws directly. This permits exact accounting and predictive comparisons while leaving the physical partition and genotype-to-path identification as separate biological hypotheses.

A dynamical scale transformation should identify what is eliminated, which effective law replaces it and how time or other units are changed. Wilson's effective-description program and Polchinski's cutoff construction provide distinct classical reference points [@wilson1983] [@polchinski1984]. The finite generator hierarchy implements an explicitly declared dynamical analogue. Its memory, initial-forcing and resolvent terms expose what an instantaneous approximation discards; they do not turn aggregation into a full implementation of the source's spatial grouping and temporal reduction.

The free-energy sign remains equation-consistent throughout. Variational free energy is bounded below by negative log evidence under its stated support conditions; negative VFE supplies a lower bound on log evidence. The published source's variational decomposition supports that convention despite an imprecise bound description in its accompanying remark. A finite posterior identity can check the probability relation without establishing the physical least-action and partition assumptions used in the broader source argument.

## Curated ontology and knowledge concordances

Generalized Notation Notation owns the model specification and admitted numerical backend. FEP_Formal owns the imported theorem foundations. The Active Inference Ontology and cognitive knowledge base serve separately as source-bound vocabulary and conceptual concordances. Genuine opaque ontology identifiers, definition availability, revision pins, mapping relations, and interpretive boundaries are recorded in \autoref{tbl:ontology-concordance}. A registry rendering establishes neither an exact semantic equivalence nor local source verification. The separate source verifier checks the selected owner bytes and actual targets.

{{ontology.concordance}}

: Ontology concordance by source, with opaque identifiers, definition availability, revision pins, mapping relations and interpretive boundaries. {#tbl:ontology-concordance}

The production atlas also reads each authored model's actual parser annotations. It verifies that the vocabulary bytes admitted from GNN match the ontology bridge's declared-label input, then checks resolved identifiers against canonical ontology terms. \autoref{tbl:native-annotations} counts the models making each declaration. An unresolved row retains its authored GNN label and has no canonical target. The local conceptual comparisons for likelihood, transition and preference are qualified separately in \autoref{tbl:ontology-concordance}. This source join checks interoperability and does not establish semantic identity or biological evidence.

{{ontology.native_annotations}}

: Native GNN ontology annotations by variable, with the authored label, the canonical target where the label resolves and the number of models making the declaration. {#tbl:native-annotations}

The resource-context GNN model and its separate reproductive audit extend the model surface with explicit assumptions. They describe a synthetic lifetime with environmental predictions. Those lifetime audits do not themselves simulate population-coupled ecological inheritance, structured genealogical sampling, or measured biological data. The separate coupled-resource study adds persistent environmental feedback and explicit parental draws, with an independently enumerated population benchmark. The audit retains native GNN operation counts, source hashes, enumerated episode probabilities and log offspring factors, and counterexample controls in its own receipt. A changed source requires a fresh receipt; prior manuscript artifacts remain historical.

## Recent mechanisms, structured model uncertainty, and empirical comparators

Recent work makes the learning–evolution bridge more discriminating. A computational construction shows how collective selection for Bayesian estimation can support Darwinian dynamics among representational units [@csillag2025]. This is a mechanism with specified information transmission and sampling, rather than a universal interpretation of every replicator equation. Biochemical habituation models supply a distinct memory mechanism based on feedback and timescale separation [@eckert2024]. A learned response therefore need not be identified with an explicitly represented posterior or inherited likelihood parameters.

A recent single-cell study combines learning-agent simulations with predictive cue-stress conditioning in Capsaspora [@knafo2026]. It supplies a concrete comparator for prospective cue interventions, while its conditioned survival contrast alone does not establish inherited model parameters or validate the present controller. A niche-construction model links memory costs, environmental persistence and ownership of learned resources [@lee2024]. Its contrasting private- and shared-resource regimes motivate the persistent-resource mechanism now executed in the coupled study and the additional memory and access mechanisms needed for richer evolutionary extensions. A resource-context label alone does not supply those mechanisms.

The scope of epistemic action also needs care. An active-reasoning simulation distinguishes information about model structure from information about states or parameters and uses Bayesian model reduction to guide observations [@friston2026reasoning]. The present action score does not acquire that structural information term merely because its likelihood model is inherited. A recent review organizes conditional correspondences between expected free energy and decision, information and control objectives while excluding several broader physical and learning questions [@sweeney2026]. These scope restrictions support explicit ablations under a shared world and reproductive map.

At a collective level, simulated parameter estimation reveals nontrivial relationships between individual and group generative models under specified boundary assumptions [@waade2025]. A successful aggregate model does not itself identify group reproduction or causal group fitness. Physical costs are another independent bridge: a thermodynamic account explicitly distinguishes usable energy flows from variational free energy [@fields2024]. Its physical and information-theoretic assumptions cannot be inferred from this project's dimensionless numerical objective.

The controlled vocabulary is cited to its archived content release [@ontology2023], with current schema, opaque term IDs and default-branch revision bound separately by the concordance. Current GNN and FEP_Formal software citations identify their version-specific archives [@gnn2026] [@fepformal2026]; the actual imported code is additionally pinned to the current inspected commits. A concept DOI, release archive, moving branch and executed source snapshot answer different provenance questions.

The numerical and figure-producing infrastructure is credited through its canonical software papers: NumPy [@harris2020], SciPy [@virtanen2020] and Matplotlib [@hunter2007]. The software inventory binds the installed releases independently of these foundation articles. JAX is credited through its official repository citation and the recorded execution version; the recommended citation supplies no DOI.

## Generalized probabilistic theories, quantum computing, and cryptography

These usages sit outside the biological argument of the main text and are easily conflated with it. Generalized probabilistic theories provide a precise mathematical meaning for alternatives to classical and quantum state spaces [@barrett2007]. They are prospective here. Post-quantum cryptography instead concerns classical cryptographic protection against quantum adversaries [@nist2024mlkem]. None of them licenses a claim that biological evolution has entered a demonstrated post-quantum dynamical regime.

Quantum computing requires an encoding, a resource and noise model, and evidence for the claimed computational advantage [@preskill2018]. Post-quantum cryptography concerns classical algorithms intended to resist quantum-computer adversaries, as in a lattice-based key-encapsulation standard [@nist2024mlkem]. It supplies a technological horizon rather than a biological inference mechanism. Keeping these meanings separate makes a broader research program possible without assigning the same evidence to representational recovery, molecular physics and computational implementation. The classical stored-bit rival in the operator Results shows why: the tested order tables do not by themselves require an operator description.
