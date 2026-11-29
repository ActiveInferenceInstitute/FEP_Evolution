# Dirichlet learning of the cue likelihood

## GNNSection
DirichletLikelihoodLearningHMM

## GNNVersionAndFlags
1.0

## ModelName
DirichletCueLikelihoodLearning

## ModelAnnotation
The supervised learning study of the experiment learns the observation likelihood
of models/evolution_agent.md from labeled draws, which that file leaves to the
study. Each of the two environmental states s has an independent Dirichlet law
over the two cue outcomes o, and pA holds the initial concentrations with the
outcome on the first axis and the state on the second, the layout of A. Each
labeled draw adds one count to the concentration of the observed outcome under
the observed state, which is the exact conjugate update because the state is
observed and not inferred. The learner's likelihood estimate is the column
normalization of its concentrations, which the learner computes directly. The
study draws the labeled states and cues from the environment it simulates,
supplies them one at a time and scores the estimate; the file authors the family
and the initial concentrations only. The audit conditions every concentration
column natively with GNN.posterior and checks that it agrees with that direct
normalization. The counting itself is algebra outside native conditioning.

## StateSpaceBlock
s[2,1,type=int]
o[2,1,type=int]
pA[2,2,type=float]

## Connections
s > o

## InitialParameterization
pA = [[1.0,1.0],[1.0,1.0]]

## Equations
pA_next[o,s] = pA[o,s] + count[o,s]
A_estimate[o,s] = pA[o,s] / sum(pA[:,s])
audit_gap[:,s] = GNN.posterior(pA[:,s]) - A_estimate[:,s]
log_predictive[o | s] = log(pA[o,s]) - log(sum(pA[:,s]))

## Time
Dynamic
DiscreteTime = draw
ModelTimeHorizon = 1

## ActInfOntologyAnnotation
s=HiddenState
o=Observation

## ModelParameters
num_hidden_states: 2
num_obs: 2
num_actions: 1
num_timesteps: 1

## RuntimeBoundary
The extractor preserves the equations as source text. The study reads the one
table below InitialParameterization and refuses a configuration, or a carrier
whose likelihood has a different shape, that disagrees with it. The labeled draws
and the count updates are supplied by the study. The file has no transition,
policy, action score or preference.

## Footer
Initial Dirichlet concentrations of the cue-likelihood learner; it authors no transition, policies, action scores or preferences.
