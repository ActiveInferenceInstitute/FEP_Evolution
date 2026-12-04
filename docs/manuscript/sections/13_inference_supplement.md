# Inference, planning and learning models

## Imported inference foundations

These equations state the numerical convention alongside the qualified FEP_Formal interfaces [@fepformal2026]. The import mapping and support qualifications appear in the formal supplement.

## Observation and action

For a prior {{sym.d}}, observation evidence {{sym.Z}} and the conditioned posterior {{sym.posterior}} are:

{{eq.bayes}}

The finite variational free energy {{sym.F}} has a joint-energy expression and a posterior-divergence decomposition:

{{eq.vfe}}

This identity makes the evidence bound and its support conditions explicit. Inference under an agent's assumed likelihood does not guarantee accurate beliefs about a different world observation law.

Counterfactual predictions propagate a belief through the agent transition and likelihood kernels:

{{eq.prediction}}

The expected free energy {{sym.G}} is evaluated under this same predictive joint distribution. Its risk-plus-ambiguity and preference-cost-minus-information forms are:

{{eq.efe}}

This finite convention is motivated by discrete active-inference process models [@friston2017] [@dacosta2020]. The information term is a property of the stated joint law. Its inclusion is not justified merely by calling the objective future variational free energy [@millidge2021]. With a uniform action prior and precision {{sym.precision}}, action probabilities are:

{{eq.policy}}

The preference-only comparison removes the information term while retaining the same predictive model and preference law. This isolates the action-objective contrast. It does not assume that information seeking improves reproduction.

## Planning and learning definitions

### Bounded contingent planning

For configured horizons {{study.planning_horizons}}, planning starts from the posterior after observation {{study.planning_observation}} and uses discount {{study.planning_discount}}. Each action value adds immediate expected free energy to the predicted observation-weighted continuation. At each future belief, continuation is the policy-weighted action value under a newly evaluated softmax policy:

{{eq.planning}}

Unsupported observation branches contribute no probability mass. The terminal continuation is zero. This finite observation-contingent recursion is a defined decision rule; its continuation is neither a hard minimum nor a log partition, and it is not asserted to solve a universal optimal-control problem. The planning study is a bounded extension, not a replacement of the controller used in the evolutionary trajectories. Classical partially observed control also plans over future observations through a belief state [@kaelbling1998], so the policy-weighted continuation can be compared with a finite-horizon reward-based controller on the same observation and transition kernels.

### Learning with observed state labels

Independent Dirichlet columns represent uncertainty about the observation likelihood. The supervised experiment supplies the outcomes and their actual generating states for {{study.learning_observations}} observations, starting from concentration {{study.dirichlet_concentration}}, which is read from the authored GNN file {{models.file.dirichlet_likelihood}}; the study refuses a configuration that states a different value, and the count update is algebra on the extracted table. Integer counts give the exact conjugate update; fractional posterior counts define a separate approximation for latent-state use:

{{eq.dirichlet_update}}

The supervised experiment does not demonstrate exact Bayesian learning from hidden states. Evaluation records likelihood divergence from the configured world and pre-update predictive log loss. The latter is a prequential score, not a held-out biological generalization result.

For the ordered outcome sequence conditional on its observed state labels, integrated evidence is:

{{eq.dirichlet_evidence}}

There is no multinomial coefficient because permutations are distinct sequences, and the distribution of state labels is not integrated by this expression. Equality with the accumulated pre-update predictive log probabilities provides an independent evidence check. Learning occurs in this separately declared supervised study; inherited likelihoods are fixed within the evolutionary experiment.
