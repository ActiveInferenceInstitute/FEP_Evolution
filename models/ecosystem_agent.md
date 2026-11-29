# Exchangeable agents sharing a persistent resource

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
1.1

## ModelName
SharedResourceLifetimeController

## ModelAnnotation
Two hidden resource states (scarce=0, replete=1), two noisy resource cues,
and two actions (harvest=0, restore=1) define one newborn's finite lifetime.
A is a noisy sensor; B predicts the next resource conditional on the agent's
own action when the other agent restores with probability one half.
The coupled world is separately specified in config/ecosystem.json and uses
both actual actions. B is its uniform-partner-action marginal, checked by the
study. An evolving nonuniform partner policy therefore induces explicit model
misspecification. Every newborn starts from D; no individual survives across
the reproductive census. The two inherited controller types differ only in
policy precision. C is raw outcome utility, not reproductive fitness.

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
B = [[[0.725, 0.375], [0.575, 0.225]], [[0.275, 0.625], [0.425, 0.775]]]
C = [0.0, 1.0]
D = [0.5, 0.5]

## Equations
q(s|o) = GNN.posterior(D(s)*A(o,s))
policy(a|o,type) = softmax(precision[type]*GNN.action_scores(A,B,log(softmax(C)),q))
B(next,current,own_action) = mean_other_action(K(next,current,own_action,other_action))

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
One controller is instantiated for each of two exchangeable interacting agents.
The external resource transition, commensurable offspring factors, fixed-size
Wright–Fisher census, and inherited resource are declared by the study.
This is a bounded ecological population toy model, not ecosystem validation.

## Signature
The run receipt records the actual model SHA256; no self-referential digest is authored.
