"""Declared portable evidence for checker tests; no production function is mocked."""

import json
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from math import sqrt
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from synthesis.dirichlet_model import (
    DIRICHLET_MODEL,
    LEARNING_RECORD,
    parse_dirichlet_source,
)
from synthesis.ecosystem_config import load_ecosystem_config
from synthesis.ecosystem_cue_sweep import run_cue_sweep
from synthesis.ecosystem_passage import run_first_passage
from synthesis.ecosystem_statistics import SCOPE as ECOSYSTEM_SCOPE
from synthesis.ecosystem_statistics import census_law, cue_use_analysis
from synthesis.ecosystem_transition import ecosystem_arms, exact_transition
from synthesis.ecosystem_types import ControllerTables
from synthesis.experiment_reference import (
    REFERENCE_MODEL,
    REFERENCE_RECORD,
    parse_reference_source,
)
from synthesis.foraging_belief import BELIEF_MODEL
from synthesis.foraging_models import (
    audit_stays,
    audit_taus,
    build_frame,
    load_foraging_config,
    planned_calls,
)
from synthesis.foraging_records import load_patch_table
from synthesis.gnn_audit_dirichlet import POSTERIOR_CASES as DIRICHLET_POSTERIOR_CASES
from synthesis.gnn_audit_foraging import TABLE
from synthesis.gnn_audit_precision import POSTERIOR_CASES as PRECISION_POSTERIOR_CASES
from synthesis.model_audit_receipt import (
    FORAGING_LEDGER,
    PASSIVE_AUDIT,
    TWO_STATE_AUDIT,
    AllModelsReceipt,
    Dimension,
    ModelAuditReceipt,
    ModelMetadata,
    NativeExecution,
    SystemsReceipt,
)
from synthesis.observation_sufficiency import (
    STATE_COUNT,
    exact_observation_witness,
)
from synthesis.paired_exit_survey import MODEL as PAIRED_MODEL
from synthesis.paired_exit_survey import exact_paired_survey_witness
from synthesis.probability import FloatArray
from synthesis.rg_memory_design import load_rg_memory_config
from synthesis.rg_memory_export import export_rg_memory
from synthesis.rg_memory_study import run_rg_memory_study
from synthesis.rg_memory_types import RGMemoryResult
from synthesis.rg_study import load_rg_config
from synthesis.study_acceptance import (
    ArmReceipt,
    EcosystemDesign,
    EcosystemReceipt,
    EcosystemSummaryReceipt,
    OperatorReceipt,
)
from synthesis.switching_acceptance import SwitchingReceipt, SwitchingSummaryReceipt
from synthesis.switching_comparator import SEMANTICS as COMPARATOR_SEMANTICS
from synthesis.switching_comparator import parse_comparator_source
from synthesis.switching_config import SwitchingConfig
from synthesis.switching_design import strategy_names
from synthesis.switching_statistics import SCOPE as SWITCHING_SCOPE
from synthesis.synaptic_precision import PRECISION_MODEL, SCREEN_STATES


@dataclass(frozen=True, slots=True)
class StayEvidence:
    """The native stay audit the committed design plans, as its archive retains it."""

    plan: dict[str, object]
    calls: FloatArray
    animals: FloatArray
    decay: FloatArray

    @property
    def total_calls(self) -> int:
        return int(self.calls.sum())


@cache
def stay_evidence() -> StayEvidence:
    """Planned stays of the committed table with their exact per-stay call counts."""
    config = load_foraging_config()
    frame = build_frame(load_patch_table(TABLE), config)
    stays = audit_stays(frame, config)
    taus = audit_taus(config)
    calls = np.maximum(np.take(frame.n_bins, stays) - 1, 0).astype(np.float64)
    plan: dict[str, object] = {
        "stays_per_animal": config.native_audit_stays_per_animal,
        "stays": int(stays.size),
        "native_calls": planned_calls(frame, stays),
        "decay_constants_s": list(taus),
        "tolerance": config.native_audit_tolerance,
    }
    return StayEvidence(
        plan,
        calls,
        np.take(frame.animal, stays).astype(np.float64),
        np.array([taus[i % len(taus)] for i in range(stays.size)], dtype=np.float64),
    )


@cache
def _rg_reference(root: Path) -> RGMemoryResult:
    return run_rg_memory_study(
        load_rg_config(root / "config/renormalization.json"),
        load_rg_memory_config(root / "config/rg_memory.json"),
    )


def retain_json(output: Path, relative: str, value: BaseModel) -> str:
    path = output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(value.model_dump_json())
    return sha256(path.read_bytes()).hexdigest()


def _archive(output: Path, relative: str) -> str:
    path = output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, fixture_probability=np.array([0.25, 0.75]))
    return sha256(path.read_bytes()).hexdigest()


def write_systems_evidence(
    output: Path, receipt: SystemsReceipt, root: Path
) -> SystemsReceipt:
    """Construct typed, explicitly declared counts and real hash-bound test files."""
    outputs = dict(receipt.outputs)
    reports: list[ModelAuditReceipt] = []
    artifacts: list[tuple[str, str]] = []
    for relative, digest in sorted(receipt.local_sources.items()):
        path = Path(relative)
        if len(path.parts) != 2 or path.parts[0] != "models" or path.suffix != ".md":
            continue
        gaussian = path.name == "synaptic_sequence.md"
        passive = path.name in PASSIVE_AUDIT
        states, observations, authored_actions, posterior_cases = (2, 2, 2, 2)
        semantics = "categorical_pomdp"
        if gaussian:
            states, observations, authored_actions, posterior_cases = (5, 20, 0, 3)
            semantics = "finite_phase_gaussian_hmm"
        if passive:
            semantics, observations, posterior_cases = PASSIVE_AUDIT[path.name]
            states, authored_actions = STATE_COUNT, 0
        comparator = path.name in TWO_STATE_AUDIT
        if comparator:
            states, observations, posterior_cases = TWO_STATE_AUDIT[path.name]
            semantics, authored_actions = COMPARATOR_SEMANTICS, 0
        screen = path.name == PRECISION_MODEL
        if screen:
            states, observations, authored_actions = (SCREEN_STATES, 1, 0)
            posterior_cases, semantics = (
                PRECISION_POSTERIOR_CASES,
                "finite_precision_screen_hmm",
            )
        learner = path.name == DIRICHLET_MODEL
        if learner:
            states, observations, authored_actions = (2, 2, 0)
            posterior_cases, semantics = (
                DIRICHLET_POSTERIOR_CASES,
                "finite_dirichlet_learning_hmm",
            )
        execution = NativeExecution(
            model_sha256=digest
            if passive or screen or comparator or learner
            else sha256(("numeric-fixture:" + relative).encode()).hexdigest(),
            posterior_calls=posterior_cases
            if authored_actions == 0
            else 8 + (stay_evidence().total_calls if path.name == BELIEF_MODEL else 0),
            action_score_calls=20 if authored_actions else 0,
        )
        reports.append(
            ModelAuditReceipt(
                path=path.name,
                metadata=ModelMetadata(
                    gnn_version=receipt.gnn_production.gnn_version,
                    revision=receipt.gnn.revision,
                    model_sha256=digest,
                    model_name=path.stem,
                    model_kind="continuous" if gaussian else "discrete",
                    gnn_section="fixture",
                    extraction_schema_version="fixture",
                    num_states=states,
                    num_observations=observations,
                    num_actions=max(1, authored_actions),
                    dimension_provenance={
                        "num_states": Dimension(value=states, source="declared fixture")
                    },
                    connections=(),
                    ontology_mapping={"s": "HiddenState"},
                ),
                semantics=semantics,
                states=states,
                observations=observations,
                authored_actions=authored_actions,
                posterior_cases=posterior_cases,
                action_cases=4 if authored_actions else 0,
                normalization_error=0.0,
                posterior_error=0.0,
                evidence_error=0.0,
                score_error=0.0 if authored_actions else None,
                smoke_probability_mass=1.0,
                execution=execution,
                boundary="Declared checker fixture, not a production execution claim.",
            )
        )
        archive = path.stem + ".npz"
        if passive:
            destination = output / "gnn-audit" / archive
            destination.parent.mkdir(parents=True, exist_ok=True)
            witness = (
                exact_paired_survey_witness()
                if path.name == PAIRED_MODEL
                else exact_observation_witness()
            )
            np.savez_compressed(destination, allow_pickle=False, **witness.arrays)
            digest = sha256(destination.read_bytes()).hexdigest()
        elif path.name == BELIEF_MODEL:
            destination = output / "gnn-audit" / archive
            destination.parent.mkdir(parents=True, exist_ok=True)
            stays = stay_evidence()
            np.savez_compressed(
                destination,
                allow_pickle=False,
                stay_native_calls=stays.calls,
                stay_belief_gap=np.zeros(stays.calls.size),
                stay_rate_gap=np.zeros(stays.calls.size),
                stay_animals=stays.animals,
                stay_decay_s=stays.decay,
            )
            digest = sha256(destination.read_bytes()).hexdigest()
        else:
            digest = _archive(output, "gnn-audit/" + archive)
        artifacts.append((archive, digest))
        outputs["gnn-audit/" + archive] = digest
    audit = AllModelsReceipt(
        source=receipt.gnn,
        native=receipt.gnn_production.model_copy(
            update={"models": tuple(item.execution for item in reports)}
        ),
        models=tuple(reports),
        artifacts=tuple(artifacts),
        local_sources=tuple(receipt.local_sources.items()),
        epoch="dedicated_all_models",
    )
    outputs["gnn-audit/summary.json"] = retain_json(
        output, "gnn-audit/summary.json", audit
    )
    ledger = output / FORAGING_LEDGER
    _ = ledger.write_text(
        json.dumps({"summary": {"belief": {"native_audit": stay_evidence().plan}}})
    )
    outputs[FORAGING_LEDGER] = sha256(ledger.read_bytes()).hexdigest()
    models = root / "models"
    for relative, record in (
        (
            REFERENCE_RECORD,
            parse_reference_source(
                (models / REFERENCE_MODEL).read_text(encoding="utf-8")
            ).summary(),
        ),
        (
            LEARNING_RECORD,
            parse_dirichlet_source(
                (models / DIRICHLET_MODEL).read_text(encoding="utf-8")
            ).ledger(receipt.local_sources["models/" + DIRICHLET_MODEL]),
        ),
    ):
        _ = (output / relative).write_text(json.dumps(record))
        outputs[relative] = sha256((output / relative).read_bytes()).hexdigest()
    config = EcosystemDesign.model_validate_json(
        (root / "config/ecosystem.json").read_bytes()
    )
    arms = tuple(
        ArmReceipt(
            arm=name,
            final_replete_fraction=0.5,
            final_type1_frequency=0.5,
            final_type1_fixation_fraction=0.0,
            mean_log_offspring=0.0,
            maximum_empirical_state_error=0.25,
        )
        for name in ("coupled", "decoupled", "neutral_reproduction")
    )
    finite_design = load_ecosystem_config(root / "config/ecosystem.json")
    model_a = np.array([[0.8, 0.3], [0.2, 0.7]])
    model_d = np.array([0.5, 0.5])
    synthetic = ControllerTables(
        model_a,
        np.zeros((2, 2)),
        np.zeros((2, 2)),
        np.array([[[0.7, 0.3], [0.4, 0.6]], [[0.2, 0.8], [0.6, 0.4]]]),
    )
    transition = np.stack(
        [exact_transition(finite_design, synthetic, arm) for arm in ecosystem_arms()]
    )
    cue_arrays, cue_summary = cue_use_analysis(
        finite_design,
        synthetic,
        model_d,
        exact_transition(finite_design, synthetic, ecosystem_arms()[0]),
    )
    coupled = exact_transition(finite_design, synthetic, ecosystem_arms()[0])
    sweep_arrays, sweep_summary = run_cue_sweep(
        finite_design,
        synthetic,
        model_d,
        coupled,
        cue_arrays["cue_shuffled_transition"],
    )
    passage_arrays, passage = run_first_passage(finite_design, synthetic, model_d)
    archive = output / "ecosystem/arrays.npz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    exact_state_law = np.stack(
        [
            census_law(finite_design, exact_transition(finite_design, synthetic, arm))
            for arm in ecosystem_arms()
        ]
    )
    checked_arrays = dict(
        model_A=model_a,
        model_D=model_d,
        controller_beliefs=synthetic.beliefs,
        controller_scores=synthetic.scores,
        controller_policies=synthetic.policies,
        transition=transition,
        exact_state_law=exact_state_law,
        **cue_arrays,
        **sweep_arrays,
        **passage_arrays,
    )
    np.savez_compressed(archive, allow_pickle=False, **checked_arrays)
    outputs["ecosystem/arrays.npz"] = sha256(archive.read_bytes()).hexdigest()
    summary = EcosystemSummaryReceipt(
        scope=ECOSYSTEM_SCOPE,
        arms=arms,
        paired_resource_effect=0.0,
        paired_resource_mcse=0.0,
        paired_type1_effect=0.0,
        paired_type1_mcse=0.0,
        neutral_selection_error=0.0,
        controller_marginal_error=0.0,
        transition_normalization_error=0.0,
        cue_use=cue_summary,
        cue_sweep=sweep_summary,
        first_passage=passage,
        native_policy_cache="Declared 2/4 native delta",
    )
    shape = (3, config.replicates, config.generations + 1)
    law_shape = (3, config.generations + 1, 6)
    ecosystem = EcosystemReceipt(
        config=config,
        summary=summary,
        source=receipt.gnn,
        native=receipt.gnn_production,
        execution=receipt.production_families["ecosystem"][0],
        model_sha256=receipt.local_sources["models/ecosystem_agent.md"],
        arrays_sha256=outputs["ecosystem/arrays.npz"],
        array_shapes=(
            ("resource", shape),
            ("type_count", shape),
            *((name, values.shape) for name, values in checked_arrays.items()),
            ("census_selected_mean", (3, 6)),
            ("census_shared_covariance", (3, 6)),
            ("census_within_history_variance", (3, 6)),
            ("census_marginal_variance", (3, 6)),
            ("census_matched_binomial_variance", (3, 6)),
            ("empirical_state_law", law_shape),
        ),
        local_sources=tuple(receipt.local_sources.items()),
    )
    outputs["ecosystem/summary.json"] = retain_json(
        output, "ecosystem/summary.json", ecosystem
    )
    outputs["operator-witness.npz"] = _archive(output, "operator-witness.npz")
    operator = OperatorReceipt(
        schema_version=1,
        study="finite_operator_classical_boundary",
        model_sha256=receipt.local_sources["models/evolution_agent.md"],
        arrays_sha256=outputs["operator-witness.npz"],
        checks={
            "kraus_completeness_error": 0.0,
            "classical_rival_order_error": 0.0,
            "diagonal_transport_error": 0.0,
            "trace_preservation_error": 0.0,
            "diagonal_kl_error": 0.0,
            "diagonal_kl": 0.1,
            "measurement_order_max_difference": 0.25,
            "projector_commutator_frobenius": sqrt(0.5),
        },
    )
    outputs["operator-witness.json"] = retain_json(
        output, "operator-witness.json", operator
    )
    switching_config = SwitchingConfig.model_validate_json(
        (root / "config/switching.json").read_bytes()
    )
    regimes = (
        len(switching_config.persistence)
        * len(switching_config.world_reliability)
        * len(switching_config.switch_cost)
    )
    count = len(strategy_names(switching_config))
    histories = 1 << switching_config.horizon
    comparator_tables = parse_comparator_source(
        (root / "models/switching_comparator.md").read_text(encoding="utf-8")
    )
    arrays_path = output / "switching/arrays.npz"
    arrays_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        arrays_path,
        allow_pickle=False,
        comparator_likelihood=comparator_tables.likelihoods,
        comparator_prior=comparator_tables.prior,
        comparator_habit=comparator_tables.habits,
    )
    outputs["switching/arrays.npz"] = sha256(arrays_path.read_bytes()).hexdigest()
    shapes = {
        "regimes": (regimes, 3),
        "policies": (regimes, count, 2, 2),
        "offspring_matrices": (regimes, count, 2, 2, 2),
        "native_policies": (len(switching_config.precision), 2, 2),
        "comparator_reliability": (3,),
        "comparator_beliefs": (3, 2, 2),
        "comparator_likelihood": (3, 2, 2),
        "comparator_prior": (2,),
        "comparator_habit": (2, 2),
        "controller_beliefs": (2, 2),
        "controller_scores": (2, 2),
        "controller_information": (2, 2),
        "preference_only_policy": (2, 2),
        "model_A": (2, 2),
        "model_B": (2, 2, 2),
        "model_C": (2,),
        "model_D": (2,),
        "exact_growth": (regimes, count),
        "reference_growth": (regimes, count),
        "sample_growth": (regimes, count, switching_config.replicates),
        "sample_histories": (
            regimes,
            switching_config.replicates,
            switching_config.horizon,
        ),
        "exact_histories": (histories, switching_config.horizon),
        "history_probability": (regimes, histories),
        "exact_path_growth": (regimes, count, histories),
        "paired_advantage": (regimes, switching_config.replicates),
        "paired_advantage_mcse": (regimes,),
    }
    switching = SwitchingReceipt(
        config=switching_config,
        summary=SwitchingSummaryReceipt(
            scope=SWITCHING_SCOPE,
            strategies=strategy_names(switching_config),
            regime_count=regimes,
            exact_history_count=histories,
            native_policy_cache="Declared 2/4 native delta",
            enumeration_error=0.0,
            neutral_growth_error=0.0,
            preference_policy_error=0.0,
            zero_precision_error=0.0,
            uninformative_cue_error=0.0,
            posterior_selection_error=0.0,
            vfe_attainment_error=0.0,
            policy_selection_error=0.0,
            raw_score_shift_error=0.0,
            agent_output_factorization_error=0.0,
            maximum_mc_error=0.0,
            maximum_mc_standardized_error=0.0,
            best_native_minus_blind_grid=0.0,
            worst_native_minus_blind_grid=0.0,
        ),
        source=receipt.gnn,
        native=receipt.gnn_production,
        execution=receipt.production_families["switching"][0],
        model_sha256=receipt.local_sources["models/phenotypic_switching.md"],
        comparator_execution=receipt.production_families["switching"][1],
        comparator_sha256=receipt.local_sources["models/switching_comparator.md"],
        comparator_identity=comparator_tables.identity,
        arrays_sha256=outputs["switching/arrays.npz"],
        array_shapes=tuple(shapes.items()),
        local_sources=tuple(receipt.local_sources.items()),
    )
    outputs["switching/summary.json"] = retain_json(
        output, "switching/summary.json", switching
    )
    _ = export_rg_memory(
        _rg_reference(root),
        output / "rg-memory",
        local_sources=tuple(receipt.local_sources.items()),
    )
    for relative in ("rg-memory/summary.json", "rg-memory/arrays.npz"):
        outputs[relative] = sha256((output / relative).read_bytes()).hexdigest()
    return receipt.model_copy(update={"outputs": outputs})
