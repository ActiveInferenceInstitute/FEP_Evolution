# Finite resource-context evolutionary agent

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
1.0

## ModelName
EvolutionResourceContextAgent

## ModelAnnotation
Three resource states (depleted, intermediate, abundant), three noisy cues,
and two actions (exploit, restore). All parameters are synthetic. A is the
agent's observation model; B is its action-dependent environmental prediction.
The audit deliberately uses the same tables for the simulated physical world,
an assumption that can be relaxed in a future misspecification study.
C contains raw utilities; the imported GNN adapter converts these by softmax.
Reproduction is NOT C, negative expected free energy, or model evidence.
The separately authored audit bridge specifies positive state-by-action
offspring multipliers and action costs. This model describes one lifetime,
not a population-coupled niche-construction process or inherited environment.

## StateSpaceBlock
s[3,1,type=float]
o[3,1,type=int]
u[2,1,type=int]
A[3,3,type=float]
B[3,3,2,type=float] # B[next_state,previous_state,action]
C[3,type=float]
D[3,type=float]

## Connections
s > o
u > s
s > s

## InitialParameterization
A = [[0.8, 0.15, 0.05], [0.15, 0.7, 0.15], [0.05, 0.15, 0.8]]
B = [[[0.85, 0.65], [0.3, 0.1], [0.05, 0.01]], [[0.14, 0.3], [0.6, 0.6], [0.3, 0.14]], [[0.01, 0.05], [0.1, 0.3], [0.65, 0.85]]]
C = [0.0, 0.4, 1.0]
D = [0.3, 0.4, 0.3]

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

## ConcordanceBoundary
Concordance authority: config/ontology_concordance.json.
Local role: s = environmental state; o = observation; u = action;
A/B/C/D = generative-model components. Evolutionary reproduction and
transmission have separately typed population roles. The annotations assert
no owl:sameAs, new external IRI, Markov blanket, or biological validation.

## Footer
Resource-context controller specification with a boundary to the concordance record. The separate one-lifetime reproduction table is supplied by the study configuration.
