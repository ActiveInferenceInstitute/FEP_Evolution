# Observation channels and initial laws of the renormalization filter

## GNNSection
FiniteCategoricalObservationHMM

## GNNVersionAndFlags
1.1

## ModelName
RGFilterChannel

## ModelAnnotation
A passive observer reads a binary report of a four-state fine census. The fine
states form two blocks of two states. The block channel A reports the block of
the fine state and errs with probability .2. The hidden channel A_hidden has the
same accuracy but reads the position inside the block, so it carries no
information about the block. Three initial fine laws are authored. D is the
uniform stationary law of the reference generators, D_block moves mass between
the two states of the first block, and D_opposing moves mass in opposite
directions in the two blocks, so that its block marginal equals that of D.
The file authors observation channels and initial laws only. The fine generator,
the block aggregation and the lifting come from the memory-closure design of the
renormalization study, and the filtering study refuses a generator whose
stationary law differs from D or whose aggregation does not match the block
structure of A.

## StateSpaceBlock
s[4,1,type=int]
o[2,1,type=int]
A[2,4,type=float]
A_hidden[2,4,type=float]
D[4,type=float]
D_block[4,type=float]
D_opposing[4,type=float]

## Connections
s > o

## InitialParameterization
A = [[0.8,0.8,0.2,0.2],[0.2,0.2,0.8,0.8]]
A_hidden = [[0.8,0.2,0.8,0.2],[0.2,0.8,0.2,0.8]]
D = [0.25,0.25,0.25,0.25]
D_block = [0.375,0.125,0.25,0.25]
D_opposing = [0.375,0.125,0.125,0.375]

## Equations
q(s | o) = GNN.posterior(D * A[o,:])
q_block(s | o) = GNN.posterior(D_block * A[o,:])
q_opposing(s | o) = GNN.posterior(D_opposing * A_hidden[o,:])

## Time
Dynamic
DiscreteTime = t
ModelTimeHorizon = 2

## ActInfOntologyAnnotation
s=HiddenState
o=Observation
A=LikelihoodMapping
A_hidden=LikelihoodMapping
D=Prior
D_block=Prior
D_opposing=Prior

## ModelParameters
model_type: passive_categorical_observation_hmm
num_timesteps: 2

## RuntimeBoundary
The admitted GNN extractor reads the passive observation layout. The native
posterior conditions every channel and initial law on both reports, and the
audit compares it with direct Bayes. The filtering study then uses the extracted
channels and laws with the generator's forecast, and its five error terms are
relative entropies of finite joint laws, not further conditioning. The file has
no transition, policy, action score or preference.

## Footer
Passive observation channels for the renormalization filter; it authors no transition, policies, action scores or preferences.
