# Bayes reference law of the experiment's identity checks

## GNNSection
FiniteCategoricalObservationHMM

## GNNVersionAndFlags
1.1

## ModelName
ExperimentBayesReference

## ModelAnnotation
A two-state hidden variable has prior D and is read through a symmetric binary
report A. The experiment compares its selection map, its variational free energy
and its evidence bound with Bayes on exactly these tables, using the first report.
The comparison is an identity check of the experiment's own computations, so the
prior and the likelihood are stated here and not chosen by the check. The file
authors the prior and the report likelihood only.

## StateSpaceBlock
s[2,1,type=int]
o[2,1,type=int]
A[2,2,type=float]
D[2,type=float]

## Connections
s > o

## InitialParameterization
A = [[0.8,0.2],[0.2,0.8]]
D = [0.25,0.75]

## Equations
q(s | o) = GNN.posterior(D * A[o,:])

## Time
Dynamic
DiscreteTime = t
ModelTimeHorizon = 1

## ActInfOntologyAnnotation
s=HiddenState
o=Observation
A=LikelihoodMapping
D=Prior

## ModelParameters
num_hidden_states: 2
num_obs: 2
num_actions: 1
num_timesteps: 1

## RuntimeBoundary
The admitted GNN extractor reads the passive observation layout. The native
posterior conditions D on both reports and the audit compares it with direct
Bayes. The experiment's identity checks then evaluate the selection map and the
free-energy identities on the first report with the same tables. The file has no
transition, policy, action score or preference.

## Footer
Prior and report likelihood of the experiment's Bayes identity checks; it authors no transition, policies, action scores or preferences.
