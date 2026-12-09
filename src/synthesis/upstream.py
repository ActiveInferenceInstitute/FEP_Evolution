"""Pinned, read-only upstream source admission and real GNN execution.

Extraction executes the admitted source bytes without upstream bytecode writes.
Only the separate numerical parity path imports JAX.
"""

import ast
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import ClassVar, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
from scipy.special import logsumexp, softmax

from .active_inference import CategoricalModel
from .gnn_orientation import CategoricalExtractor, admitted_canonical_transition
from .probability import bayes_update, entropy, kl_divergence
from .source_admission import (
    DEFAULT_MANIFEST,
    SourceReceipt,
    UpstreamError,
    verify_source,
)

__all__ = [
    "DEFAULT_MANIFEST",
    "GNNModelMetadata",
    "GNNParity",
    "SourceReceipt",
    "UpstreamError",
    "extractor_module",
    "gnn_source_version",
    "inspect_gnn_model",
    "load_gnn_model",
    "verify_gnn_parity",
    "verify_source",
]


@contextmanager
def _extractor(source: SourceReceipt) -> Iterator[ModuleType]:
    """Load the small admitted dependency closure without executing the pipeline."""
    if any(name == "gnn" or name.startswith("gnn.") for name in sys.modules):
        raise UpstreamError(
            "GNN already imported; use a fresh process for pinned admission"
        )
    loaded: list[str] = []
    try:
        for relative, _ in source.owners:
            if (
                not relative.endswith(".py")
                or relative == "src/gnn/execute/jax/semantic_runner.py"
            ):
                continue
            path = Path(relative)
            parts = path.with_suffix("").parts[1:]
            package = parts[-1] == "__init__"
            name = ".".join(parts[:-1] if package else parts)
            module = ModuleType(name)
            module.__file__ = str(Path(source.root) / relative)
            module.__package__ = name if package else name.rpartition(".")[0]
            if package:
                module.__path__ = []
            sys.modules[name] = module
            loaded.append(name)
            exec(  # noqa: S102 - execute only the hash-admitted owner closure
                compile(source.read_owner(relative), module.__file__, "exec"),
                module.__dict__,
            )
        yield sys.modules["gnn.extract.pomdp_extractor"]
    finally:
        for name in reversed(loaded):
            del sys.modules[name]


extractor_module = _extractor


def gnn_source_version(source: SourceReceipt) -> str:
    """Read the literal version from hash-admitted package source, not host metadata."""
    module = ast.parse(source.read_owner("src/gnn/__init__.py"))
    values = [
        node.value.value
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "__version__"
            for target in node.targets
        )
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]
    if len(values) != 1 or not values[0] or values[0] != values[0].strip():
        raise UpstreamError("GNN source requires one literal package version")
    return values[0]


class GNNDimension(BaseModel):
    """An upstream dimension and its actual inference/default provenance."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    value: int | None
    source: str


class GNNModelMetadata(BaseModel):
    """Actual headless extraction with source identity and declared ontology labels.

    Labels are checked against GNN's declared vocabulary. Their placeholder OBO
    URIs are never emitted as canonical ontology identifiers; the separate
    current Active Inference Ontology concordance owns those mappings.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="ignore"
    )
    gnn_version: str
    revision: str
    model_sha256: str
    model_name: str
    model_kind: Literal["discrete", "continuous"]
    gnn_section: str | None
    extraction_schema_version: str
    num_states: int = Field(ge=1)
    num_observations: int = Field(ge=1)
    num_actions: int = Field(ge=1)
    dimension_provenance: dict[str, GNNDimension]
    connections: list[tuple[str, str, str]]
    ontology_mapping: dict[str, str]


def inspect_gnn_model(
    path: Path | str,
    root: Path | str,
    manifest: Path = DEFAULT_MANIFEST,
    *,
    strict_validation: bool = True,
) -> GNNModelMetadata:
    """Inspect through imported GNN methods without running the full pipeline.

    Gaussian-adapter authors may explicitly choose ``strict_validation=False``;
    this does not turn the categorical extractor into a Gaussian executor.
    """
    source = verify_source(root, "gnn", manifest)
    with _extractor(source) as extractor:
        spec = extractor.extract_pomdp_from_file(
            Path(path),
            strict_validation=strict_validation,
            strict_probabilities=strict_validation,
            on_error="raise",
            insert_default_c=False,
        )
        if spec is None:
            raise UpstreamError("GNN metadata extraction produced no model")
        payload = spec.to_dict()
        # GNN's dictionary omits this parsed field; preserve the admitted result.
        payload["gnn_section"] = spec.gnn_section
    payload.update(
        gnn_version=gnn_source_version(source),
        revision=source.revision,
        model_sha256=sha256(Path(path).read_bytes()).hexdigest(),
    )
    metadata = GNNModelMetadata.model_validate(payload)
    if not metadata.ontology_mapping:
        raise UpstreamError("GNN metadata requires ActInfOntologyAnnotation")
    vocabulary = TypeAdapter(dict[str, JsonValue]).validate_json(
        source.read_owner("src/gnn/ontology/act_inf_ontology_terms.json")
    )
    unknown = set(metadata.ontology_mapping.values()) - set(vocabulary)
    if unknown:
        raise UpstreamError(
            "Undeclared GNN ontology labels: " + ", ".join(sorted(unknown))
        )
    return metadata


def load_gnn_model(
    path: Path | str,
    root: Path | str,
    manifest: Path = DEFAULT_MANIFEST,
) -> CategoricalModel:
    """Extract explicit A/B/C/D and convert raw utility C to outcome preferences.

    This bounded profile accepts single-factor discrete models with a detected B
    orientation or an explicit canonical B-axis declaration. Upstream defaults and
    silent probability normalization are refused.
    """
    source = verify_source(root, "gnn", manifest)
    with _extractor(source) as extractor:
        if not isinstance(extractor, CategoricalExtractor):
            raise UpstreamError("GNN categorical extraction API is unavailable")
        spec = extractor.extract_pomdp_from_file(
            Path(path),
            strict_validation=True,
            strict_probabilities=True,
            on_error="raise",
            insert_default_c=False,
        )
        if spec is None or spec.model_kind != "discrete":
            raise UpstreamError("Expected a discrete GNN model")
        provenance = spec.matrix_provenance
        if provenance is None:
            raise UpstreamError("GNN matrix provenance is unavailable")
        for key in "ABCD":
            if provenance.get(key, {}).get("source") != "InitialParameterization":
                raise UpstreamError(
                    f"GNN requires explicit {key} in InitialParameterization"
                )
        orientation = provenance["B"]
        admitted = admitted_canonical_transition(
            np.asarray(spec.B_matrix, dtype=np.float64),
            orientation.get("declared_order"),
            orientation.get("declared_order_explicit"),
            (spec.num_states, spec.num_states, spec.num_actions),
        )
        if orientation.get("contradiction") or (
            orientation.get("detected_order") is None and not admitted
        ):
            raise UpstreamError("Ambiguous or contradictory B orientation")
        canonical = extractor.canonicalize_pomdp(spec)
        a_matrix, b_matrix, d_vector = (
            canonical.A_matrix,
            canonical.B_matrix,
            canonical.D_vector,
        )
        if a_matrix is None or b_matrix is None or d_vector is None:
            raise UpstreamError("GNN canonical matrices are incomplete")
        utilities = np.asarray(canonical.C_vector, dtype=float)
        if utilities.ndim != 1 or not np.all(np.isfinite(utilities)):
            raise UpstreamError("C must be a finite raw utility vector")
    model = CategoricalModel(
        a_matrix,
        b_matrix,
        softmax(utilities),
        d_vector,
    )
    if (
        model.A.shape != (spec.num_observations, spec.num_states)
        or model.B.shape[2] != spec.num_actions
    ):
        raise UpstreamError("Authored dimensions disagree with extracted matrices")
    return model


@dataclass(frozen=True, slots=True)
class GNNParity:
    """Actual GNN JAX execution compared with local finite inference."""

    revision: str
    model_sha256: str
    jax_version: str
    max_posterior_error: float
    max_action_score_error: float
    observations_checked: int
    actions_checked: int
    gnn_version: str


def verify_gnn_parity(
    path: Path | str,
    root: Path | str,
    manifest: Path = DEFAULT_MANIFEST,
) -> GNNParity:
    """Execute GNN's posterior/action_scores; fail on any finite-model mismatch.

    GNN scores raw C utility + mutual information. Our negative EFE subtracts
    logsumexp(C); therefore compare after adding that action-independent constant.
    """
    import jax
    import jax.numpy as jnp

    source = verify_source(root, "gnn", manifest)
    model = load_gnn_model(path, root, manifest)
    with _extractor(source) as extractor:
        spec = extractor.extract_pomdp_from_file(
            Path(path),
            strict_validation=True,
            strict_probabilities=True,
            on_error="raise",
            insert_default_c=False,
        )
        utilities = np.asarray(spec.C_vector, dtype=float)
    owner = "src/gnn/execute/jax/semantic_runner.py"
    runner = ModuleType("_fep_evolution_pinned_gnn_semantics")
    exec(  # noqa: S102 - execute admitted upstream numerical methods
        compile(source.read_owner(owner), str(Path(source.root) / owner), "exec"),
        runner.__dict__,
    )
    posterior_error, score_error = 0.0, 0.0
    prior_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        a, b, c = (jnp.asarray(value) for value in (model.A, model.B, utilities))
        for observation in range(model.A.shape[0]):
            belief, _ = bayes_update(model.D, model.A[observation])
            upstream_q = runner.posterior(a[observation] * jnp.asarray(model.D))
            upstream_scores = np.asarray(runner.action_scores(a, b, c, upstream_q))
            if not np.all(np.isfinite(upstream_q)) or not np.all(
                np.isfinite(upstream_scores)
            ):
                raise UpstreamError(
                    "GNN execution returned nonfinite beliefs or scores"
                )
            local_scores = np.array(
                [
                    -kl_divergence(model.A @ (model.B[:, :, action] @ belief), model.C)
                    - float(
                        np.array(
                            [
                                entropy(model.A[:, state])
                                for state in range(model.D.size)
                            ]
                        )
                        @ (model.B[:, :, action] @ belief)
                    )
                    + logsumexp(utilities)
                    for action in range(model.B.shape[2])
                ]
            )
            posterior_error = max(
                posterior_error, float(np.max(np.abs(belief - upstream_q)))
            )
            score_error = max(
                score_error, float(np.max(np.abs(local_scores - upstream_scores)))
            )
    finally:
        jax.config.update("jax_enable_x64", prior_x64)
    if (
        not np.isfinite(posterior_error + score_error)
        or max(posterior_error, score_error) > 1e-10
    ):
        raise UpstreamError(
            f"GNN numerical parity failed: posterior={posterior_error}, score={score_error}"
        )
    return GNNParity(
        source.revision,
        sha256(Path(path).read_bytes()).hexdigest(),
        jax.__version__,
        posterior_error,
        score_error,
        model.A.shape[0],
        model.B.shape[2],
        gnn_source_version(source),
    )
