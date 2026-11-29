# Comparators of the phenotype-switching study

## GNNSection
FiniteCategoricalObservationHMM

## GNNVersionAndFlags
1.1

## ModelName
SwitchingComparatorCue

## ModelAnnotation
Two comparison arms of the switching study are authored here.

The greedy comparator of the switching study reads the same private cue as the
authored controller but knows the physical cue reliability of the world it lives
in. Hidden state s is the mismatch coordinate of models/phenotypic_switching.md:
matched is state zero and mismatched is state one. The cue o is a noisy report of
the mismatch. One symmetric likelihood is authored for each physical reliability
the study varies, A_world0 for the uninformative world, A_world1 for the middle
world and A_world2 for the most reliable. Each world reports the true mismatch
with the stated probability on the diagonal. The comparator resets its prior to D
at every lifetime and keeps no history, so each cue is conditioned on D alone.
The comparator's choice of the action that maximizes arithmetic expected offspring
uses the study's offspring values and switching cost, which are not part of an
observer's tables.

The cue-blind comparators read no cue and so carry a habit, a prior over the two
actions with no cue axis, in place of a likelihood. E_stay never switches the
inherited phenotype and E_switch always does. Every cue-blind policy of the study
is the mixture of the two habits with the study's switch rate as the weight of
E_switch, the same for either cue, and the study's rate grid and its refinement of
that grid are sweeps of this one family.

## StateSpaceBlock
s[2,1,type=int]
o[2,1,type=int]
A_world0[2,2,type=float]
A_world1[2,2,type=float]
A_world2[2,2,type=float]
D[2,type=float]
E_stay[2,type=float]
E_switch[2,type=float]

## Connections
s > o

## InitialParameterization
A_world0 = [[0.5,0.5],[0.5,0.5]]
A_world1 = [[0.7,0.3],[0.3,0.7]]
A_world2 = [[0.9,0.1],[0.1,0.9]]
D = [0.5,0.5]
E_stay = [1.0,0.0]
E_switch = [0.0,1.0]

## Equations
q_world0(s | o) = GNN.posterior(D * A_world0[o,:])
q_world1(s | o) = GNN.posterior(D * A_world1[o,:])
q_world2(s | o) = GNN.posterior(D * A_world2[o,:])
blind_policy(u | o) = (1 - rate) * E_stay(u) + rate * E_switch(u)

## Time
Dynamic
DiscreteTime = t
ModelTimeHorizon = 1

## ActInfOntologyAnnotation
s=HiddenState
o=Observation
A_world0=LikelihoodMapping
A_world1=LikelihoodMapping
A_world2=LikelihoodMapping
D=Prior
E_stay=Habit
E_switch=Habit

## ModelParameters
num_hidden_states: 2
num_obs: 2
num_actions: 1
num_timesteps: 1

## RuntimeBoundary
The admitted GNN extractor reads the passive observation layout. The native
posterior conditions D on both cues in each world, and the audit compares it with
direct Bayes. The study then scores each action by the posterior probability that
the action's expressed phenotype matches the environment, and mixes the two
habits into each cue-blind policy. No habit is conditioned, so the audit checks
that every mixture is a policy with identical rows. The file has no transition,
action score or preference.

## Footer
Cue likelihoods, reset prior and cue-blind habits of the switching comparators; it authors no transition, action scores or preferences.
