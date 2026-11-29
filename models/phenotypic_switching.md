# A finite phenotype-switching controller in mismatch coordinates

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
1.1

## ModelName
PhenotypicMismatchController

## ModelAnnotation
Hidden state s is environment XOR inherited phenotype: matched=0, mismatched=1.
Observation o is a private noisy mismatch cue. Action u retains=0 or switches=1
the inherited phenotype. B is identity/swap on mismatch during the lifetime,
when the physical environment is held fixed. It does not give phenotype actions
causal control over the external environment. Authored A assumes reliability .9;
the study varies physical cue reliability separately and records that mismatch.
Each lifetime resets its inference prior to D, with no history filtering.
C is outcome utility preferring a match, not offspring or log offspring.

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
A = [[0.9, 0.1], [0.1, 0.9]]
B = [[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]]
C = [1.0, 0.0]
D = [0.5, 0.5]

## Equations
q(s|o) = GNN.posterior(D(s)*A(o,s))
policy(u|o) = softmax(precision*GNN.action_scores(A,B,log(softmax(C)),q))
s = environment XOR inherited_phenotype
expressed_phenotype = inherited_phenotype XOR u

## Time
Dynamic
DiscreteTime=t
ModelTimeHorizon=1

## ActInfOntologyAnnotation
A=LikelihoodMapping
B=TransitionMatrix
C=Preferences
D=Prior
s=HiddenState
o=Observation
u=Action

## ModelParameters
num_hidden_states: 2
num_obs: 2
num_actions: 2
num_timesteps: 1

## Footer
The study separately declares a shared Markov environment, private independent
cue/action draws, positive expected offspring, switching cost and phenotype
inheritance. Expected-abundance matrices describe the large-cohort limit.
Finite-horizon log abundance is not an asymptotic exponent or an empirical fit.

## Signature
The execution receipt records actual source SHA256 and numeric fingerprint.
