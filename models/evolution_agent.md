# Finite evolutionary agent

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
1.0

## ModelName
EvolutionCueActionAgent

## ModelAnnotation
Two hidden environmental states, two observed cues, and two interventions.
This model specifies agent beliefs; biological reproduction is a separate bridge.
C contains raw outcome utilities, converted by softmax to preferred outcomes.

## StateSpaceBlock
s[2,1,type=float]
o[2,1,type=int]
u[2,1,type=int]
A[2,2,type=float]
B[2,2,2,type=float] # B[next_state,previous_state,action]
C[2,type=float]
D[2,type=float]

## Connections
s > o
u > s
s > s

## InitialParameterization
A = [[0.9, 0.2], [0.1, 0.8]]
B = [[[0.9, 0.2], [0.3, 0.1]], [[0.1, 0.8], [0.7, 0.9]]]
C = [0.0, 1.0]
D = [0.5, 0.5]

## Time
Dynamic
DiscreteTime = t
ModelTimeHorizon = 1

## ActInfOntologyAnnotation
A=LikelihoodMapping
B=TransitionMatrix
C=Preferences
D=Prior
s=HiddenState
o=Observation
u=Action

## Footer
Inherited sensory controller specification; the generative model, not the world process, is authored here. Cue and transition kernels, costs and offspring multipliers are supplied by the study configuration.
