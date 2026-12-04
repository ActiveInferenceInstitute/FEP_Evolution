## Generative filtering, precision learning, and synaptic adaptation

### Filtering, parameter adaptation, and structural intervention remain distinct

The recovered inference relation conditions a finite hidden-state law on a specified observation model. Parameter and contact updates alter the model evaluated at later times; they are additional mechanisms rather than consequences of posterior normalization. Thus a conditional predictive improvement can establish the behavior of the declared composite intervention while leaving integrated parameter evidence and a biological learning mechanism open.

The auxiliary learning study recovers a known observation law from labeled synthetic observations. The sequence study evaluates conditional predictions on observations generated with independent noise. Recovery of a specified observation law and prediction on a held-out sequence test different parts of the model.

The synaptic example separates inference about the current phase from slower updates of parameters and contacts. The model conditions its phase estimates on observations generated from the specified phase dynamics.

### Adapting contacts and precision changes the conditional held-out score

The terminal adaptive-minus-fixed conditional held-out score is {{synaptic.paired_endpoint_effect}} nats per lifetime, with paired replicate standard deviation {{synaptic.paired_endpoint_sd}} and Monte Carlo standard error {{synaptic.paired_endpoint_mcse}}. The individual paired effects, rounded to whole nats, are {{synaptic.paired_endpoint_effects_rounded}}, so the mean rests on {{paper.config.synaptic.replicates}} independent pairs and aggregates all sensors over {{paper.config.synaptic.time_samples}} samples per lifetime. Model parameters are adapted from generated training observations; independent held-out noise evaluates the current contact arrangement. Because adaptation can change that arrangement, this contrast evaluates the complete configured intervention rather than separate predictors fitted to a common observation dataset.

### The crossed design separates relocation from precision adaptation

The paired contrast combines contact relocation with precision learning, and its score is computed on each arm's own sensors. The crossed design fixes or relocates contacts and fixes or adapts precision in all {{crossed.arms}} combinations, with shared latent drive, training noise, held-out noise and relocation proposals within each replicate. Each arm is scored at the final cycle on its own held-out sensors and on a common target, the summed log posterior probability assigned to the true latent phase at each held-out sample.

{{crossed.table}}

: Final-cycle held-out scores in nats per lifetime, as mean with paired standard error across replicates in parentheses. Rows give the {{crossed.arms}} arms and the {{crossed.contrasts}} contrasts; the main effect of relocation averages relocated minus fixed contacts over the precision conditions, the main effect of adaptation averages adapted minus fixed precision over the contact conditions, and the interaction is the relocation effect under adapted precision minus that under fixed precision. {#tbl:synaptic-crossed}

\autoref{tbl:synaptic-crossed} reports the readouts. On the arms' own sensors, relocation changes the final score by {{crossed.heldout.effect.contacts.mean}} nats with standard error {{crossed.heldout.effect.contacts.se}}, adaptation by {{crossed.heldout.effect.precision.mean}} nats with standard error {{crossed.heldout.effect.precision.se}}, and the interaction is {{crossed.heldout.effect.interaction.mean}} with standard error {{crossed.heldout.effect.interaction.se}}. On the common target the same contrasts are {{crossed.target.effect.contacts.mean}}, {{crossed.target.effect.precision.mean}} and {{crossed.target.effect.interaction.mean}}, with standard errors {{crossed.target.effect.contacts.se}}, {{crossed.target.effect.precision.se}} and {{crossed.target.effect.interaction.se}}.

The {{crossed.scores}} readouts answer different questions. The own-sensor score asks how well an arm predicts the observations its contacts produce, so it rises when sensing becomes easier to predict, for example when learned precision tracks the noise of the sensors an arm actually has. The target score asks how well the arm decodes a latent phase that is the same for every arm. Where the {{crossed.scores}} columns of \autoref{tbl:synaptic-crossed} have opposite signs, an own-sensor gain reflects what the sensors read and how confidently the filter is calibrated to them, not better decoding of the wave. In this synthetic setting {{crossed.reading}}, so the own-sensor contrast alone would overstate what the interventions do for inference about the latent phase. The scores condition on filtering beliefs at frozen learned parameters, and the standard errors describe replicate variability in this synthetic design only.

\autoref{fig:multiscale-structure} locates structural feedback within the lifetime and distinguishes it from the separately defined aggregation of a population-scale generator.

![Conceptual relation between inference, structural parameters, and multiscale descriptions. Particular-partition roles motivate the diagram, while the generator experiment supplies a separate executable state aggregation. The feedback arrows represent precision adaptation and contact relocation in the synthetic model. Red marks observations, behavior, and accumulated evidence. Blue marks the generative model, its constraints, and posterior beliefs. Green marks the retained-state closure check.](figures/multiscale_structure.pdf){#fig:multiscale-structure}

### Trajectories and sequence diagnostics relate structural change to predictive score

The trajectories show how inferred phase, contact precision, and structural change relate to alignment and predictive scores. The shuffled-time endpoint probes sensitivity to sequence order. Predictive log likelihood is evaluated at adapted parameter values; precision adaptation conditions on filtered residuals.

The paired adaptation histories and contact states in \autoref{fig:synaptic-selection} show when structural change occurs relative to alignment and predictive score.

![GNN conditioning and structural adaptation in synthetic sequences. Adaptive and fixed-contact histories use paired random streams. Precision and contact snapshots describe the structural intervention; conditional prediction and cyclic alignment provide distinct readouts. Scores condition on the adapted parameters.](figures/synaptic_selection.pdf){#fig:synaptic-selection}

\autoref{fig:synaptic-sequence} shows the first adaptive replicate at the first and final selection cycles. The held-out trajectories and shuffled-sequence endpoints appear in \autoref{fig:synaptic-selection}.

![GNN phase inference in the first adaptive replicate at the first and final selection cycles. Panels A and B show the shared presynaptic activity, C and D the synaptic input, and E and F the posterior phase probabilities. Each posterior is computed before the corresponding precision update.](figures/synaptic_sequence.pdf){#fig:synaptic-sequence}

The retained data support reconstruction of the state updates, fitted parameters, contacts and observation sequence. A measured learning claim would additionally require an observation and intervention design that separates changes in the latent process from changes in sensing or structure. Neither a shuffled-sequence contrast nor held-out synthetic noise by itself establishes an inherited neural or organismal mechanism.

### Planning protocols agree at the first step and are compared at longer horizons

The planning table retains the observation-contingent and unobserved continuation protocols. Their single-step action values agree by construction. At longer horizons they compare information access under the same supplied model and policy-weighted continuation rule. The independent test model discriminates the protocols and the native execution record confirms future posterior operations only for contingent planning. These are controlled synthetic decision calculations, with no claim that lower cumulative EFE necessarily increases reproductive output.
