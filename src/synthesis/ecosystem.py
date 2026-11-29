"""Native GNN controllers in a coupled two-agent ecological population."""

import os
from hashlib import sha256
from pathlib import Path
from typing import Final

import numpy as np

from .ecosystem_config import EcosystemConfig
from .ecosystem_controller import native_controller
from .ecosystem_cue_sweep import run_cue_sweep
from .ecosystem_passage import run_first_passage
from .ecosystem_simulation import simulate_ecosystem
from .ecosystem_statistics import cue_use_analysis, state_laws, summarize_ecosystem
from .ecosystem_transition import ecosystem_arms, exact_demography, resource_kernel
from .ecosystem_types import EcosystemResult, retain_arrays
from .gnn_runtime import runtime_receipt
from .probability import FloatArray
from .source_admission import UpstreamError, verify_source
from .upstream import load_gnn_model

ROOT: Final = Path(__file__).resolve().parents[2]


def run_ecosystem(
    config: EcosystemConfig,
    *,
    gnn_root: Path | None = None,
    model_path: Path | None = None,
) -> EcosystemResult:
    """Retain actual events and an independently enumerated transition benchmark.

    This function never resets a shared GNN receipt epoch. The returned execution
    records only calls added while building this model's exact finite policy table.
    """
    selected = os.environ.get("GNN_ROOT")
    if gnn_root is None and not selected:
        raise UpstreamError("Ecosystem execution requires GNN_ROOT")
    root = Path(selected) if gnn_root is None and selected is not None else gnn_root
    if root is None:
        raise UpstreamError("Ecosystem source root is unavailable")
    path = ROOT / "models/ecosystem_agent.md" if model_path is None else model_path
    digest = sha256(path.read_bytes()).hexdigest()
    source = verify_source(root, "gnn")
    model = load_gnn_model(path, root)
    controller, execution, marginal_error = native_controller(config, model)
    arrays: dict[str, FloatArray] = dict(simulate_ecosystem(config, controller))
    demography = tuple(
        exact_demography(config, controller, arm) for arm in ecosystem_arms()
    )
    transition: FloatArray = np.stack([law.transition for law in demography])
    exact, empirical = state_laws(config, arrays, transition)
    cue_arrays, cue_use = cue_use_analysis(
        config, controller, model.D, demography[0].transition
    )
    sweep_arrays, cue_sweep = run_cue_sweep(
        config,
        controller,
        model.D,
        demography[0].transition,
        cue_arrays["cue_shuffled_transition"],
    )
    arrays.update(cue_arrays)
    arrays.update(sweep_arrays)
    passage_arrays, passage = run_first_passage(config, controller, model.D)
    arrays.update(passage_arrays)
    arrays.update(
        controller_beliefs=controller.beliefs.copy(),
        controller_scores=controller.scores.copy(),
        controller_policies=controller.policies.copy(),
        transition=transition,
        census_selected_mean=np.stack([law.selected_mean for law in demography]),
        census_shared_covariance=np.stack(
            [law.shared_covariance for law in demography]
        ),
        census_within_history_variance=np.stack(
            [law.within_history_variance for law in demography]
        ),
        census_marginal_variance=np.stack([law.census_variance for law in demography]),
        census_matched_binomial_variance=np.stack(
            [law.matched_binomial_variance for law in demography]
        ),
        exact_state_law=exact,
        empirical_state_law=empirical,
        joint_resource_kernel=np.stack(
            [resource_kernel(config, arm.feedback) for arm in ecosystem_arms()]
        ),
        precision=np.asarray(config.precision, dtype=np.float64),
        reproduction=np.asarray(config.reproduction, dtype=np.float64),
        action_cost=np.asarray(config.action_cost, dtype=np.float64),
        model_A=model.A.copy(),
        model_B=model.B.copy(),
        model_C=model.C.copy(),
        model_D=model.D.copy(),
    )
    native = runtime_receipt()
    if native.revision != source.revision or Path(native.root) != Path(source.root):
        raise UpstreamError(
            "Ecosystem numerical execution differs from admitted GNN identity"
        )
    if (
        sha256(path.read_bytes()).hexdigest() != digest
        or verify_source(root, "gnn") != source
    ):
        raise UpstreamError(
            "Ecosystem model or upstream sources changed during execution"
        )
    return EcosystemResult(
        config,
        retain_arrays(arrays),
        summarize_ecosystem(arrays, marginal_error, cue_use, cue_sweep, passage),
        source,
        native,
        execution,
        digest,
    )
