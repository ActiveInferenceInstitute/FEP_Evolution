import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from pydantic import JsonValue

from .manuscript import ManuscriptValue
from .notation import equation_keys

_THEOREM_DECLARATION: Final = re.compile(r"^(?:theorem|lemma)\s+(\w+)", re.MULTILINE)
_DIRECT_IMPORT: Final = re.compile(r"^import\s+(\S+)\s*$", re.MULTILINE)
_UPSTREAM_PREFIX: Final = "FepSketches."

# Lean namespace under which each upstream module exports the declarations that
# the downstream target can use. A module whose namespace occurs only on #check
# lines is reference-checked and carries no proof obligation.
MODULE_NAMESPACE: Final[dict[str, str]] = {
    "finite_probability": "FiniteLaw",
    "finite_information": "FiniteInformation",
    "decision_risk": "DecisionRisk",
    "active_inference": "ActiveInference",
    "information_geometry": "InformationGeometry",
    "geometric_optimization": "GeometricOptimization",
    "temporal_inference": "TemporalInference",
    "finite_markov_dynamics": "FiniteMarkovDynamics",
}


@dataclass(frozen=True, slots=True)
class CrosswalkRow:
    """One manuscript equation and the evidence class behind it."""

    equation: str
    theorems: tuple[str, ...]
    hypotheses: str
    divergence: str
    status: str


PARTIAL: Final = "Compiled in part"
TOTALIZED: Final = "Totalized finite"
NOT_APPLICABLE: Final = "Not applicable"

CROSSWALK: Final[tuple[CrosswalkRow, ...]] = (
    CrosswalkRow(
        "selection",
        ("selection_eq_posterior",),
        "Nonnegative weights, positive mean",
        NOT_APPLICABLE,
        "Compiled",
    ),
    CrosswalkRow(
        "price",
        ("weighted_price", "selection_mutation_price"),
        "Nonnegative weights, positive mean weight; assigned descendant trait or shared-carrier kernel",
        NOT_APPLICABLE,
        "Compiled",
    ),
    CrosswalkRow(
        "rectangular_price",
        ("selection_mutation_price_general",),
        "Distinct carriers, positive mean weight",
        NOT_APPLICABLE,
        "Compiled",
    ),
    CrosswalkRow(
        "changing_fitness_accounting",
        ("selection_mutation_changed_evaluation",),
        "Shared carrier, paired evaluations",
        NOT_APPLICABLE,
        "Compiled",
    ),
    CrosswalkRow(
        "sequential_selection",
        ("selection_comp",),
        "Product weight has positive mean",
        NOT_APPLICABLE,
        "Compiled",
    ),
    CrosswalkRow(
        "formal_vfe_selection",
        ("likelihood_selection_attains_vfe", "likelihood_selection_unique_vfe"),
        "Positive predictive evidence",
        TOTALIZED,
        "Compiled",
    ),
    CrosswalkRow(
        "formal_policy_selection",
        ("policy_posterior_eq_selection",),
        "Full support, any real precision",
        NOT_APPLICABLE,
        "Compiled",
    ),
    CrosswalkRow(
        "formal_action_output",
        ("infer_select_act_expected_output",),
        "Full support, consistent interface",
        NOT_APPLICABLE,
        "Compiled",
    ),
    CrosswalkRow(
        "rg_nested_semigroup_defect",
        ("rg_nested_two_lag_defect",),
        "Product of fine propagators",
        NOT_APPLICABLE,
        "Compiled",
    ),
    CrosswalkRow(
        "paired_cause_calibration",
        ("pairedRead_prevalence_identified", "pairedRead_calibration_unique"),
        "Specific reads, conditionally independent detection (the overlap weight is the product of the read weights), positive overlap",
        NOT_APPLICABLE,
        "Compiled",
    ),
    CrosswalkRow(
        "fitness_gain",
        ("selection_fitness_gain", "selection_mean_fitness_nondecreasing"),
        "Nonnegative weights, positive mean; a single weight function evaluated before and after",
        NOT_APPLICABLE,
        "Compiled",
    ),
    CrosswalkRow(
        "breeder_projection_residual",
        ("linear_selection_normal_equations", "linear_selection_price_differential"),
        "Residual orthogonal to the measured traits; selection differential only, no transmission term",
        NOT_APPLICABLE,
        PARTIAL,
    ),
    CrosswalkRow(
        "finite_population_moments",
        ("sample_average_covariance", "indicator_covariance"),
        "Nonempty census; common within-draw covariance, vanishing cross-draw covariance; inverse-census scaling and Bernoulli factor only",
        NOT_APPLICABLE,
        PARTIAL,
    ),
    CrosswalkRow(
        "wf_fixation_conditioning",
        (
            "doobKernel_mul_weight",
            "doobKernel_two_step_weight",
            "doobKernel_comp_of_positive",
        ),
        "Finite horizon, nonnegative terminal weight, positive endpoint evidence; any fallback row at zero evidence",
        NOT_APPLICABLE,
        PARTIAL,
    ),
    CrosswalkRow(
        "ecosystem_observed_record",
        ("censorAt_observed_deadline", "censorAt_nested", "censorAt_map_nested"),
        "Finite window, deadline within the window; events at or before the deadline retained, later events censored",
        NOT_APPLICABLE,
        PARTIAL,
    ),
    CrosswalkRow(
        "ecosystem_observed_record",
        (
            "deadlineCauseWeight_nonnegative",
            "deadlineCauseWeight_after_censor",
            "deadlineCause_evidence_censor",
            "deadlineCause_conditioning_censor",
        ),
        "Indicator cause-by-deadline likelihood; positive event probability for conditioning",
        NOT_APPLICABLE,
        PARTIAL,
    ),
    CrosswalkRow(
        "ecosystem_observed_record",
        (
            "later_deadline_not_recoverable_from_censoring",
            "later_deadline_evidence_not_recoverable",
        ),
        "Earlier deadline strictly before a later deadline inside the window; no universal likelihood of the earlier record",
        NOT_APPLICABLE,
        PARTIAL,
    ),
    CrosswalkRow(
        "paired_exit_bounds",
        ("pairedRead_competing_prevalence_sharp",),
        "Real-valued algebra over caller-supplied masses; interval sharpness only, no inclusion-exclusion content",
        NOT_APPLICABLE,
        PARTIAL,
    ),
    CrosswalkRow(
        "rg_entropy_chain",
        ("finiteKL_partition_reference_lift",),
        "Strictly positive reference, positive block masses under each law, supplied conditional lift; chain identity only",
        TOTALIZED,
        PARTIAL,
    ),
    CrosswalkRow(
        "rg_entropy_budget",
        (
            "rg_coarse_KL_change",
            "rg_coarse_KL_increases_iff",
            "rg_coarse_KL_contraction_from_reference_lift",
        ),
        "Caller-supplied real splits at each time; algebraic corollary with no KL content",
        NOT_APPLICABLE,
        PARTIAL,
    ),
    CrosswalkRow(
        "rg_observation_vfe_gap",
        ("coarse_vfe_reference_lift_gap",),
        "Strictly positive posterior, positive block masses, shared evidence term; gap identity only",
        TOTALIZED,
        PARTIAL,
    ),
    CrosswalkRow(
        "encounter_forward_backward",
        ("map_forwardBackwardSmoothing_of_pullback",),
        "Nonnegative messages, positive evidence, backward message pulled back from the readout; the message recursion is not formalized",
        NOT_APPLICABLE,
        PARTIAL,
    ),
    CrosswalkRow(
        "rg_future_evidence_factorization",
        ("smoothingNormalizer_preserved_forall_iff",),
        "Finite carriers, equality for every preparation law; signed weights permitted",
        NOT_APPLICABLE,
        "Compiled",
    ),
    CrosswalkRow(
        "rg_marked_closure",
        ("weighted_block_preservation_iff_rowwise",),
        "Weighted block-mass preservation for every preparation law; finite rowwise test, signed weights permitted",
        NOT_APPLICABLE,
        PARTIAL,
    ),
    CrosswalkRow(
        "rg_survival_closure",
        ("weighted_block_preservation_iff_rowwise",),
        "Single-step equivalence under a survival weight; the implication for every later lag is not formalized",
        NOT_APPLICABLE,
        PARTIAL,
    ),
    CrosswalkRow(
        "transmission_information_loss",
        ("selection_joint_information_preserved",),
        "Joint law, strictly positive prior and channel",
        TOTALIZED,
        "Compiled",
    ),
    CrosswalkRow(
        "transmission_information_loss",
        (
            "selection_joint_sparse",
            "transmission_loss",
            "transmission_contracts",
            "transmission_eq_iff_posterior",
            "transmission_eq_iff_recovery",
            "transmission_eq_iff_weights",
        ),
        "Sparse shared channel, nonnegative weights and positive mean",
        TOTALIZED,
        "Compiled",
    ),
    CrosswalkRow(
        "rg_closure",
        (),
        "Matrix exponential solver tolerance",
        NOT_APPLICABLE,
        "Numerical",
    ),
    CrosswalkRow(
        "mcse",
        (),
        "Independent replicate sampling",
        NOT_APPLICABLE,
        "Numerical",
    ),
)


# Displays that have a compiled counterpart, with the declarations that carry
# it. This map is maintained independently of CROSSWALK so that a display cannot
# acquire or lose a compiled counterpart without a matching crosswalk row.
DISPLAY_THEOREMS: Final[dict[str, tuple[str, ...]]] = {
    "selection": ("selection_eq_posterior",),
    "price": ("weighted_price", "selection_mutation_price"),
    "rectangular_price": ("selection_mutation_price_general",),
    "changing_fitness_accounting": ("selection_mutation_changed_evaluation",),
    "sequential_selection": ("selection_comp",),
    "fitness_gain": ("selection_fitness_gain", "selection_mean_fitness_nondecreasing"),
    "breeder_projection_residual": (
        "linear_selection_normal_equations",
        "linear_selection_price_differential",
    ),
    "finite_population_moments": ("sample_average_covariance", "indicator_covariance"),
    "wf_fixation_conditioning": (
        "doobKernel_mul_weight",
        "doobKernel_two_step_weight",
        "doobKernel_comp_of_positive",
    ),
    "ecosystem_observed_record": (
        "censorAt_observed_deadline",
        "censorAt_nested",
        "censorAt_map_nested",
        "deadlineCauseWeight_nonnegative",
        "deadlineCauseWeight_after_censor",
        "deadlineCause_evidence_censor",
        "deadlineCause_conditioning_censor",
        "later_deadline_not_recoverable_from_censoring",
        "later_deadline_evidence_not_recoverable",
    ),
    "paired_cause_calibration": (
        "pairedRead_prevalence_identified",
        "pairedRead_calibration_unique",
    ),
    "paired_exit_bounds": ("pairedRead_competing_prevalence_sharp",),
    "formal_vfe_selection": (
        "likelihood_selection_attains_vfe",
        "likelihood_selection_unique_vfe",
    ),
    "formal_policy_selection": ("policy_posterior_eq_selection",),
    "formal_action_output": ("infer_select_act_expected_output",),
    "rg_nested_semigroup_defect": ("rg_nested_two_lag_defect",),
    "rg_entropy_chain": ("finiteKL_partition_reference_lift",),
    "rg_entropy_budget": (
        "rg_coarse_KL_change",
        "rg_coarse_KL_increases_iff",
        "rg_coarse_KL_contraction_from_reference_lift",
    ),
    "rg_observation_vfe_gap": ("coarse_vfe_reference_lift_gap",),
    "encounter_forward_backward": ("map_forwardBackwardSmoothing_of_pullback",),
    "rg_future_evidence_factorization": ("smoothingNormalizer_preserved_forall_iff",),
    "rg_marked_closure": ("weighted_block_preservation_iff_rowwise",),
    "rg_survival_closure": ("weighted_block_preservation_iff_rowwise",),
    "transmission_information_loss": (
        "selection_joint_information_preserved",
        "selection_joint_sparse",
        "transmission_loss",
        "transmission_contracts",
        "transmission_eq_iff_posterior",
        "transmission_eq_iff_recovery",
        "transmission_eq_iff_weights",
    ),
}


def _check_display_coverage(
    rows: tuple[CrosswalkRow, ...], displays: dict[str, tuple[str, ...]]
) -> None:
    """Require the rows to carry exactly the displays' compiled counterparts."""
    carried: dict[str, set[str]] = {}
    for row in rows:
        if row.theorems:
            carried.setdefault(row.equation, set()).update(row.theorems)
    problems = [
        equation + ": " + ", ".join(sorted(set(names) - carried.get(equation, set())))
        for equation, names in displays.items()
        if set(names) - carried.get(equation, set())
    ]
    if problems:
        raise ValueError(
            "Compiled displays lack crosswalk rows: " + "; ".join(problems)
        )
    unlisted = [
        equation + ": " + ", ".join(sorted(names - set(displays.get(equation, ()))))
        for equation, names in carried.items()
        if names - set(displays.get(equation, ()))
    ]
    if unlisted:
        raise ValueError(
            "Crosswalk theorems missing from the display map: " + "; ".join(unlisted)
        )


def lean_theorem_names(text: str) -> tuple[str, ...]:
    """Names of the theorem and lemma declarations in Lean source text."""
    return tuple(_THEOREM_DECLARATION.findall(text))


def crosswalk_table(
    lean_text: str,
    rows: tuple[CrosswalkRow, ...] = CROSSWALK,
    displays: dict[str, tuple[str, ...]] | None = None,
) -> str:
    """Render the equation-to-theorem crosswalk, rejecting stale or missing rows.

    The default display map is checked only against the default rows; a caller
    rendering a custom row set passes its own map or none.
    """
    declared = set(lean_theorem_names(lean_text))
    registered = set(equation_keys())
    missing = sorted(
        {name for row in rows for name in row.theorems if name not in declared}
    )
    if missing:
        raise ValueError(
            "Crosswalk theorems absent from Evolution.lean: " + ", ".join(missing)
        )
    unknown = sorted({row.equation for row in rows if row.equation not in registered})
    if unknown:
        raise ValueError(
            "Crosswalk equations are not registered: " + ", ".join(unknown)
        )
    expected = DISPLAY_THEOREMS if displays is None and rows is CROSSWALK else displays
    if expected is not None:
        unregistered = sorted(set(expected) - registered)
        if unregistered:
            raise ValueError(
                "Display map equations are not registered: " + ", ".join(unregistered)
            )
        _check_display_coverage(rows, expected)
    lines = [
        "| Equation | Theorem | Hypotheses | Divergence | Status |",
        "|-----|-------------------|----------------|-------|------|",
    ]
    for row in rows:
        theorems = (
            ", ".join("`" + name + "`" for name in row.theorems)
            if row.theorems
            else "None"
        )
        lines.append(
            "| \\eqref{eq:"
            + row.equation
            + "} | "
            + theorems
            + " | "
            + row.hypotheses
            + " | "
            + row.divergence
            + " | "
            + row.status
            + " |"
        )
    return "\n".join(lines)


def lean_direct_imports(text: str) -> tuple[str, ...]:
    """Modules named by the import lines of Lean source text."""
    return tuple(_DIRECT_IMPORT.findall(text))


def proof_used_modules(lean_text: str) -> frozenset[str]:
    """Upstream modules whose namespace occurs outside #check reference lines."""
    body = "\n".join(
        line for line in lean_text.splitlines() if not line.startswith("#check")
    )
    used: set[str] = set()
    for module in _upstream_modules(lean_text):
        namespace = MODULE_NAMESPACE.get(module)
        if namespace is None:
            raise ValueError("No Lean namespace registered for module: " + module)
        if re.search(r"\b" + re.escape(namespace) + r"\b", body):
            used.add(module)
    return frozenset(used)


def _upstream_modules(lean_text: str) -> tuple[str, ...]:
    return tuple(
        name.removeprefix(_UPSTREAM_PREFIX)
        for name in lean_direct_imports(lean_text)
        if name.startswith(_UPSTREAM_PREFIX)
    )


def formal_values(
    root: Path, pins: dict[str, JsonValue]
) -> tuple[ManuscriptValue, ...]:
    values: list[ManuscriptValue] = []

    def add(key: str, rendered: str, source: str) -> None:
        values.append(ManuscriptValue(key, rendered, source))

    theorem_names = lean_theorem_names((root / "formal/Evolution.lean").read_text())
    if not theorem_names:
        raise ValueError("No downstream formal theorem declarations")
    add(
        "formal.theorems",
        "\n".join("- `Evolution." + name + "`" for name in theorem_names),
        "formal/Evolution.lean:theorem declarations",
    )
    add(
        "tables.formal_crosswalk",
        crosswalk_table((root / "formal/Evolution.lean").read_text()),
        "src/synthesis/formal_report.py:CROSSWALK; formal/Evolution.lean:theorem declarations",
    )
    interfaces = (
        (
            "Finite probability",
            "finite_probability",
            "FEP.FiniteKernel.posterior_mul_predictive",
            "Posterior times positive evidence equals prior times likelihood. Local selection additionally identifies weights with that likelihood.",
        ),
        (
            "Conditional output covariance",
            "finite_probability",
            "FEP.FiniteKernel.predictive",
            "The downstream covariance_predictive_decomposition uses row-conditional and between-row covariance. The selected-ancestor corollary composes that law with positive-mean reproductive reweighting. The separate finite-batch result requires a common same-draw covariance and vanishing cross-draw covariance.",
        ),
        (
            "Finite information",
            "finite_information",
            "FEP.FiniteInformation.finiteKL_eq_crossEntropy_sub_entropy",
            "Finite normalized laws and a strictly positive reference law. Totalized real logarithms do not extend this statement to disjoint support.",
        ),
        (
            "Native finite-measure KL",
            "finite_information",
            "FEP.FiniteInformation.klDiv_finiteWeightMeasure",
            "Finite measurable carriers, nonnegative weights, and positive reference weight wherever the first weight is nonzero. The native ENNReal divergence retains measure semantics; probability normalization is an additional condition.",
        ),
        (
            "Joint-law information preservation",
            "finite_information",
            "FEP.FiniteInformation.finiteKL_joint_chain_rule",
            "The downstream selection_joint_information_preserved theorem applies the actual upstream chain rule to the selected and ancestral laws passed through a channel while retaining ancestry. Strict positivity of the ancestral reference and channel licenses this logarithmic identity.",
        ),
        (
            "Selection through sparse transmission",
            "decision_risk",
            "FEP.DecisionRisk.finiteKL_gap_eq_posterior",
            "Nonnegative weights of positive mean preserve absolute continuity with respect to the ancestral law. The output loss is the average divergence of ancestor posteriors under the selected output law. Null outputs contribute nothing.",
        ),
        (
            "Information geometry",
            "information_geometry",
            "FEP.InformationGeometry.fisherMetric_nonneg",
            "The ScoreModel finite normalized law supplies nonnegative Fisher self-pairing. Strict positivity and identifiability require additional hypotheses; no unique evolutionary optimum follows.",
        ),
        (
            "Active inference",
            "active_inference",
            "FEP.ActiveInference.expectedFreeEnergy_eq_risk_add_ambiguity",
            "GenerativeModel FullSupport supplies positive predictions and preferences. The pragmatic-minus-information sign is a defined objective. The downstream policy_posterior_eq_selection theorem uses this actual model's policy prior and exponential EFE weights; it does not identify those weights with biological offspring.",
        ),
        (
            "Likelihood selection and variational recognition",
            "active_inference",
            "FEP.ActiveInference.variationalFreeEnergy_eq_surprisal_iff",
            "At positive predictive evidence, downstream likelihood selection of the model-predicted state law attains the actual upstream VFE bound and uniquely characterizes equality. Sparse posteriors are admitted by this totalized finiteKL definition. Ordinary logarithmic or extended-real interpretations additionally require recognition to be absolutely continuous with respect to the posterior.",
        ),
        (
            "Policy, action, and external output",
            "active_inference",
            "FEP.ActiveInference.inferSelectActJoint_factorization",
            "The downstream infer_select_act_expected_output theorem integrates a supplied output over the upstream joint. FullSupport and ActionInterface consistency are explicit. The downstream infer_select_act_transmitted_price theorem uses a family of these model-predictive arithmetic weights in rectangular Price accounting. Nonnegative output, positive population mean output, and a separate transmission kernel are required. The downstream infer_select_act_stochastic_output_mean composes the upstream joint with a normalized action–state output kernel and recovers the arithmetic mean of the conditional outputs.",
        ),
        (
            "Paired-read calibration",
            "temporal_inference",
            "FEP.TemporalInference.pairedRead_prevalence_of_specific",
            "Specific observers with conditionally independent detection and positive overlap identify the finite cause mass. The downstream pairedRead_prevalence_identified theorem uses this imported identity under those assumptions.",
        ),
        (
            "Terminal tilt and smoothing",
            "temporal_inference",
            "FEP.TemporalInference.terminalTiltJoint_eq_smoothing",
            "A nonnegative terminal weight with positive backward mean equates the endpoint-conditioned joint with terminal weighting of the original joint, for any fallback row at zero evidence. The downstream joint_doob_eq_selection and its composed-step counterpart reuse the upstream identities; the horizon is finite.",
        ),
        (
            "Finite Markov dynamics",
            "finite_markov_dynamics",
            "FEP.FiniteMarkovDynamics.weightedBlockMass_forall_laws_iff_rowwise",
            "Preservation of weighted block masses for every preparation law is equivalent to a finite rowwise test. The downstream weighted_block_preservation_iff_rowwise restates it over the downstream readout map. The statement is algebraic and permits signed weights; it is not a closure theorem for iterated dynamics.",
        ),
        (
            "Geometric optimization",
            "geometric_optimization",
            "FEP.GeometricOptimization.replicator_naturalGradient_equivalence",
            "CategoricalFisherCarrier supplies the positive law and Fisher lowering on simplex tangents. No mutation or solver-convergence theorem follows.",
        ),
    )
    formal_pin = pins.get("fep_formal")
    if not isinstance(formal_pin, dict) or not isinstance(
        formal_pin.get("revision"), str
    ):
        raise TypeError("Missing formal source revision")
    formal_text = (root / "formal/Evolution.lean").read_text()
    interface_text: list[str] = []
    used = proof_used_modules(formal_text)
    for title, module, theorem, condition in interfaces:
        if "import FepSketches." + module not in formal_text:
            raise ValueError("Formal interface is not imported: " + module)
        if module not in used:
            condition += " Reference-checked only: the downstream target prints this declaration and no downstream proof uses the module."
        link = (
            "https://github.com/ActiveInferenceInstitute/fep_formal/blob/"
            + str(formal_pin["revision"])
            + "/src/fep_formal/formal/"
            + module
            + ".lean"
        )
        interface_text.append(
            f"**{title}.** Imported module [FepSketches.{module}]({link}).\n\nTheorem interface: **{theorem}**.\n\n{condition}"
        )
    add(
        "formal.imports",
        "\n\n".join(interface_text),
        "formal/Evolution.lean; config/upstream_sources.json; qualified upstream theorem declarations",
    )
    direct = _upstream_modules(formal_text)
    roles = tuple(
        "- `FepSketches."
        + module
        + "`: "
        + (
            "used by downstream proofs"
            if module in used
            else "reference-checked only, used by no downstream proof"
        )
        for module in direct
    )
    add(
        "formal.direct_imports",
        "\n".join(roles),
        "formal/Evolution.lean:import lines and namespace use",
    )
    pinned_modules = formal_pin.get("modules")
    if not isinstance(pinned_modules, list) or not all(
        isinstance(name, str) for name in pinned_modules
    ):
        raise TypeError("Missing formal module closure")
    pinned_names = tuple(str(name) for name in pinned_modules)
    absent = sorted(set(direct) - set(pinned_names))
    if absent:
        raise ValueError(
            "Direct imports missing from the pinned module closure: "
            + ", ".join(absent)
        )
    transitive = tuple(name for name in pinned_names if name not in direct)
    add(
        "formal.transitive_imports",
        ", ".join("`FepSketches." + name + "`" for name in transitive),
        "config/upstream_sources.json:fep_formal.modules; formal/Evolution.lean:import lines",
    )
    version = formal_pin.get("version")
    if not isinstance(version, str):
        raise TypeError("Missing formal source version")
    add(
        "formal.release_version",
        "v" + version,
        "config/upstream_sources.json:fep_formal.version",
    )
    return tuple(values)
