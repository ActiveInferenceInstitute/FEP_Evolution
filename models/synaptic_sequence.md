# Finite phase Gaussian synaptic reconstruction

## GNNSection
FinitePhaseGaussianObservationHMM

## GNNVersionAndFlags
1.0

## ModelName
FinitePhaseSynapticSequence

## ModelAnnotation
Five discrete phase states, twenty continuous Gaussian observation channels.
The authored layout, phase angles and prior below are parsed by the pinned GNN
extractor and consumed by synthesis.synaptic_study. Gaussian log likelihoods
are calculated by that explicit adapter; GNN semantic_runner.posterior performs
the actual conditioning. The Gaussian emission adapter constructs observation
densities; Gamma parameter adaptation remains a conditional learning approximation.

## StateSpaceBlock
s[5,1,type=int]
o[20,1,type=float]
precision[20,type=float]
expected_contacts[20,type=int]
phase_angles[5,type=float]
D[5,type=float]

## Connections
s > o
precision > o
s > s

## InitialParameterization
expected_contacts = [0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4]
phase_angles = [0.0,1.2566370614359172,2.5132741228718345,3.7699111843077517,5.026548245743669]
D = [0.2,0.2,0.2,0.2,0.2]

## ModelParameters
model_type = gaussian_observation_hmm
num_timesteps = 120
configuration = config/synaptic.json

## Equations
mu[k,j] = exp(kappa * (cos(phase_angles[k] - phase_angles[expected_contacts[j]]) - 1))
o[t,j] ~ Normal(mu[s[t],j], precision[j]^(-1))
B[next,current] = (1 - advance) * I[next=current] + advance * I[next=(current+1) mod 5]
advance = waves * 5 / time_samples
log_likelihood[k] = 0.5 * sum_j(log(precision[j]/(2*pi)) - precision[j]*(o[j]-mu[k,j])^2)
q[t] = GNN.posterior(scaled_exp(log(B*q[t-1]) + log_likelihood))

## Time
Dynamic
DiscreteTime = t
ModelTimeHorizon = 120

## ActInfOntologyAnnotation
s=HiddenState
o=Observation
precision=Precision
D=Prior

## RuntimeBoundary
Equations document the adapter contract; the extractor preserves them as source
text, not executable expressions. config/synaptic.json supplies all study settings
and may override cycle and time counts for bounded tests. The Python adapter builds
B from these settings and uses the parsed phase angles, contact labels and D.
Physical observations use smoothly varying phase, not the finite phase grid.

## Footer
Gaussian-observation phase model; study settings come from config/synaptic.json and the Python adapter supplies the Gaussian emission.
