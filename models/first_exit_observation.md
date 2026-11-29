# Passive observation of a two-offspring census

## GNNSection
FiniteCategoricalObservationHMM

## GNNVersionAndFlags
1.1

## ModelName
FirstExitAscertainment

## ModelAnnotation
One passive analyst observes a finite first-exit process at census 1 and forecasts
the retained census outcome at census 2. Two live states distinguish environmental
phase 0 and phase 1 while the two absorbing states record loss and fixation.
For a mixed cohort, two offspring sample parents independently with focal-type
probability 1/2 in phase 0 and 1/4 in phase 1. Conditional on staying mixed, the
next phase is drawn from the declared phase transition. These are synthetic
process parameters. No observing agent changes reproduction or the environment.

Observation rows, in order, are mixed grade A, mixed grade B, seen loss, seen
fixation, missing, and a structurally impossible record. The baseline A uses
proportional live grades and constant non-detection. A_phase changes only the
fine live-grade split. A_detection also redistributes cause-specific detection
probability while preserving the marginal probability of detecting an exit under
the declared preparation. A scheduled no-read is external to these emission
tables. The canonical qualitative record and target partitions are declared in
the study. The positive-support semantics of each record are assessed separately.

## StateSpaceBlock
s[4,1,type=int]
o[6,1,type=int]
A[6,4,type=float]
A_phase[6,4,type=float]
A_detection[6,4,type=float]
B[4,4,type=float] # B[next_state,previous_state]
D[4,type=float]

## Connections
s > o
s > s

## InitialParameterization
A = [[0.375,0.375,0,0],[0.375,0.375,0,0],[0,0,0.75,0],[0,0,0,0.75],[0.25,0.25,0.25,0.25],[0,0,0,0]]
A_phase = [[0.5,0.25,0,0],[0.25,0.5,0,0],[0,0,0.75,0],[0,0,0,0.75],[0.25,0.25,0.25,0.25],[0,0,0,0]]
A_detection = [[0.5,0.25,0,0],[0.25,0.5,0,0],[0,0,0.671875,0],[0,0,0,0.953125],[0.25,0.25,0.328125,0.046875],[0,0,0,0]]
B = [[0.375,0.125,0,0],[0.125,0.25,0,0],[0.25,0.5625,1,0],[0.25,0.0625,0,1]]
D = [0.5,0.5,0,0]

## Equations
prior_at_record = B * D
q(s_1 | r) = GNN.posterior(prior_at_record * A_r[r,:])
next_outcome = retained_outcome * B * q(s_1 | r)

## Time
Dynamic
DiscreteTime = census
ModelTimeHorizon = 2

## ActInfOntologyAnnotation
s=HiddenState
o=Observation
A=LikelihoodMapping
A_phase=LikelihoodMapping
A_detection=LikelihoodMapping
B=TransitionMatrix
D=Prior

## ModelParameters
model_type: passive_categorical_observation_hmm
num_timesteps: 2

## RuntimeBoundary
The pinned GNN extractor admits the authored passive state, transition, and
observation layout. Native GNN posterior conditions on actual record likelihoods.
There are no control variables, policy scores, or preferences. The independent
reference sums rational probabilities of all initial, observed and future census
states before aggregating the first-exit target.

## Footer
Passive observation model for a two-offspring census; it authors no policies, action scores or preferences.
