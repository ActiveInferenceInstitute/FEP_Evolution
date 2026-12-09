# Synthetic clonal forager with a noisy two-state cue

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
1.1

## ModelName
BiologicalClonalForager

## ModelAnnotation
Two hidden resource states, two observed cues and two actions. The cue is
reliable with probability .85, and an action moves the resource state with
probability .9 or .8 under the two transition kernels. C holds raw outcome
utilities; their softmax is the preferred outcome law (.8, .2). Each lifetime
starts from the prior D. The model specifies agent beliefs only. The world
cue process, reproduction table, action cost and policy precision of each
inherited carrier are separate declarations in config/biological_settings.json,
and the cue-strength sweep of the ensemble study overrides A alone, leaving B,
C and D as extracted from this file.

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
A = [[0.85, 0.15], [0.15, 0.85]]
B = [[[0.9, 0.2], [0.1, 0.8]], [[0.1, 0.8], [0.9, 0.2]]]
C = [-0.2231435513142097, -1.6094379124341003]
D = [0.5, 0.5]

## Equations
q(s|o) = GNN.posterior(D(s)*A(o,s))
policy(u|o) = softmax(precision*GNN.action_scores(A,B,log(softmax(C)),q))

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
B_tensor_order: next_state_previous_state_action
num_timesteps: 1

## Footer
The forager is a synthetic clonal agent. Policy precision is inherited and is
declared by the study configuration, not by this file. Reproduction, action
cost and the world cue process are external bridge assumptions, and C is outcome
utility rather than reproductive fitness.

## Signature
The execution receipt records actual source SHA256 and numeric fingerprint.
