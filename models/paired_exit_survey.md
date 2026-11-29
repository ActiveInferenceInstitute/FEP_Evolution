# Paired observers of one finite census

## GNNSection
FiniteCategoricalObservationHMM

## GNNVersionAndFlags
1.1

## ModelName
PairedExitSurvey

## ModelAnnotation
Two passive observers read one fixed census state. The state at that census is
mixed with environmental phase 0, mixed with phase 1, absorbing loss, or
absorbing fixation. The ordered reports for each read are no detection, seen
loss, and seen fixation. Neither read separates the two mixed phases or produces
false detections. No reproductive transition occurs between the two readings.
The B transition is used only after both reads to forecast the next census.

A and D specify the conditionally independent design. For each exit cause, both
reads detect it with probability one half. A_dependent and D_dependent specify
an alternative latent preparation and joint detector on the same state carrier.
Both conditional detection marginals and their dependence may change by cause.
Their unconditional full pair law under the specified preparation is the same.
That identity does not identify the next true census after a double miss.
The transition B is common to both preparations. No observing agent changes
the biological process.

The nine observation rows follow row-major order on the ordered alphabet:
no/no, no/loss, no/fixation, loss/no, loss/loss, loss/fixation, fixation/no,
fixation/loss, fixation/fixation. The two discordant cause pairs are
structurally impossible in either design.

## StateSpaceBlock
s[4,1,type=int]
o[9,1,type=int]
A[9,4,type=float]
A_dependent[9,4,type=float]
B[4,4,type=float] # B[next_state,previous_state]
D[4,type=float]
D_dependent[4,type=float]

## Connections
s > o
s > s

## InitialParameterization
A = [[1,1,0.25,0.25],[0,0,0.25,0],[0,0,0,0.25],[0,0,0.25,0],[0,0,0.25,0],[0,0,0,0],[0,0,0,0.25],[0,0,0,0],[0,0,0,0.25]]
A_dependent = [[1,1,0.30357142857142855,0.0625],[0,0,0.23214285714285715,0],[0,0,0,0.3125],[0,0,0.23214285714285715,0],[0,0,0.23214285714285715,0],[0,0,0,0],[0,0,0,0.3125],[0,0,0,0],[0,0,0,0.3125]]
B = [[0.375,0.125,0,0],[0.125,0.25,0,0],[0.25,0.5625,1,0],[0.25,0.0625,0,1]]
D = [0.25,0.1875,0.40625,0.15625]
D_dependent = [0.25,0.1875,0.4375,0.125]

## Equations
q(s | o) = GNN.posterior(D * A[o,:])
q_dependent(s | o) = GNN.posterior(D_dependent * A_dependent[o,:])
next_outcome = retained_outcome * B * q(s | o)

## Time
Dynamic
DiscreteTime = census
ModelTimeHorizon = 2

## ActInfOntologyAnnotation
s=HiddenState
o=Observation
A=LikelihoodMapping
A_dependent=LikelihoodMapping
B=TransitionMatrix
D=Prior
D_dependent=Prior

## ModelParameters
model_type: passive_categorical_observation_hmm
num_timesteps: 2

## RuntimeBoundary
The admitted GNN extractor reads the paired observation model. Its native
posterior operator conditions each supported fine and binary observation.
The cause-blind observation law sums the declared fine pair rows. The
next-census prediction advances this posterior through the declared B. The
independent oracle enumerates rational census paths before normalizing.
This model has no authored policies, action scores, or preferences.

## Footer
Passive paired-survey observation model; it authors no policies, action scores or preferences.
