# Gamma precision learning and two-hypothesis precision screen

## GNNSection
GammaPrecisionScreenHMM

## GNNVersionAndFlags
1.0

## ModelName
SynapticPrecisionLearning

## ModelAnnotation
The observation precision of each of twenty sensor channels is learned during the
synaptic study, and each channel is screened after every cycle. This file authors
the parameters of that learning, which models/synaptic_sequence.md leaves to the
study. Each channel has a Gamma law over its observation precision with initial
shape gamma_shape and rate gamma_rate; the fixed-precision arms use its mean. The
screen is a two-state hidden variable h that says whether a channel reads at the
low or the high precision in precision_hypothesis, with prior D. The evidence for
each hypothesis is the Gaussian log density of the channel's cycle residual at
that precision, so the screening posterior is the conditioning of D on that
evidence. The adapter calculates the evidence from the cycle's expected squared
residual; GNN semantic_runner.posterior performs the conditioning. The Gamma
update that follows each cycle conditions on filtering beliefs rather than a joint
posterior, so it is an approximation and not an inference of this file.

## StateSpaceBlock
h[2,1,type=int]
o[1,1,type=float]
precision_hypothesis[2,type=float]
D[2,type=float]
gamma_shape[1,type=float]
gamma_rate[1,type=float]

## Connections
h > o
precision_hypothesis > o

## InitialParameterization
precision_hypothesis = [0.5,8.0]
D = [0.5,0.5]
gamma_shape = [2.0]
gamma_rate = [2.0]

## Equations
log_evidence[h] = 0.5 * (samples * log(precision_hypothesis[h]) - precision_hypothesis[h] * residual)
q(h | residual) = GNN.posterior(D[h] * exp(log_evidence[h]))
precision[j] ~ Gamma(gamma_shape, gamma_rate)
gamma_shape_next = gamma_shape + samples / 2
gamma_rate_next = gamma_rate + residual / 2
precision_estimate = gamma_shape / gamma_rate

## Time
Dynamic
DiscreteTime = cycle
ModelTimeHorizon = 1

## ActInfOntologyAnnotation
h=HiddenState
o=Observation
precision_hypothesis=Precision
D=Prior
gamma_shape=GammaParameter
gamma_rate=GammaParameter

## ModelParameters
num_hidden_states: 2
num_obs: 1
num_actions: 1
num_timesteps: 1

## RuntimeBoundary
The extractor preserves the equations as source text. The study code reads the
four tables below InitialParameterization and refuses a configuration that states
different values. The residual statistic, the sample count and the evidence are
supplied by the study; the file authors the hypotheses, the screen prior and the
initial Gamma hyperparameters only. It has no transition, policy, action score or
preference.

## Footer
Precision hypotheses, screen prior and Gamma hyperparameters of the synaptic study; it authors no transition, policies, action scores or preferences.
