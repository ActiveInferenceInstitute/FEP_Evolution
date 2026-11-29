"""Fail-closed, real-execution audit of all canonical authored GNN model files."""

import os
import re
from hashlib import sha256
from pathlib import Path
from typing import Final

from .dirichlet_model import DIRICHLET_MODEL
from .experiment_reference import REFERENCE_MODEL
from .foraging_belief import BELIEF_MODEL
from .gnn_audit_categorical import audit_categorical
from .gnn_audit_comparator import audit_switching_comparator
from .gnn_audit_dirichlet import audit_dirichlet_likelihood
from .gnn_audit_filter import audit_filter_channel
from .gnn_audit_foraging import audit_foraging_belief
from .gnn_audit_gaussian import audit_gaussian
from .gnn_audit_observation import audit_observation, audit_paired_survey
from .gnn_audit_precision import audit_precision_screen
from .gnn_audit_reference import audit_bayes_reference
from .gnn_audit_types import AllModelsAudit, AllModelsReport, ModelAudit
from .gnn_runtime import reset_session, runtime_receipt
from .observation_sufficiency import MODEL as OBSERVATION_MODEL
from .paired_exit_survey import MODEL as PAIRED_MODEL
from .rg_filter_model import FILTER_MODEL
from .source_admission import UpstreamError, verify_source
from .switching_comparator import COMPARATOR_MODEL
from .synaptic_precision import PRECISION_MODEL
from .upstream import inspect_gnn_model

MODELS: Final = Path(__file__).resolve().parents[2] / "models"

# Mirrors ``REQUIRED_SECTIONS`` in the pinned GNN ``gnn/schemas/section_contract.py``.
# The file is outside the admitted extractor closure, so a test compares this
# tuple with the pinned source rather than importing it.
REQUIRED_SECTIONS: Final[tuple[str, ...]] = (
    "GNNSection",
    "GNNVersionAndFlags",
    "ModelName",
    "ModelAnnotation",
    "StateSpaceBlock",
    "Connections",
    "InitialParameterization",
    "Time",
    "Footer",
)
_HEADING: Final = re.compile(r"^## +(\S+)\s*$", re.MULTILINE)


def missing_required_sections(text: str) -> tuple[str, ...]:
    """Return the pinned required GNN sections absent from a model's headings."""
    present = set(_HEADING.findall(text))
    return tuple(name for name in REQUIRED_SECTIONS if name not in present)


def audit_all_gnn_models(
    root: Path | None = None, model_dir: Path = MODELS
) -> AllModelsAudit:
    """Start a dedicated receipt epoch; invoke in a separate production child process.

    Every regular Markdown model is audited. Unsupported models raise rather than
    becoming skipped catalog entries. A Gaussian model explicitly uses its real
    observation adapter; no categorical defaults manufacture an action space.
    """
    selected = os.environ.get("GNN_ROOT")
    if root is None:
        if not selected:
            raise UpstreamError("The all-model audit requires GNN_ROOT")
        root = Path(selected)
    source = verify_source(root, "gnn")
    paths = tuple(sorted(model_dir.glob("*.md")))
    if not paths or any(path.is_symlink() or not path.is_file() for path in paths):
        raise UpstreamError(
            "Canonical GNN models must be nonempty regular source files"
        )
    for path in paths:
        missing = missing_required_sections(path.read_text(encoding="utf-8"))
        if missing:
            raise UpstreamError(
                f"{path.name} lacks required GNN sections: {', '.join(missing)}"
            )
    initial = tuple((path, sha256(path.read_bytes()).hexdigest()) for path in paths)
    reset_session(root)
    records: list[ModelAudit] = []
    for path, digest in initial:
        gaussian = path.name == "synaptic_sequence.md"
        metadata = inspect_gnn_model(path, root, strict_validation=not gaussian)
        if metadata.model_sha256 != digest:
            raise UpstreamError("GNN model source changed before its audit")
        if gaussian:
            records.append(audit_gaussian(path, root, metadata))
        elif path.name == OBSERVATION_MODEL:
            records.append(audit_observation(path, root, metadata))
        elif path.name == PAIRED_MODEL:
            records.append(audit_paired_survey(path, root, metadata))
        elif path.name == FILTER_MODEL:
            records.append(audit_filter_channel(path, root, metadata))
        elif path.name == BELIEF_MODEL:
            records.append(audit_foraging_belief(path, root, metadata))
        elif path.name == REFERENCE_MODEL:
            records.append(audit_bayes_reference(path, root, metadata))
        elif path.name == COMPARATOR_MODEL:
            records.append(audit_switching_comparator(path, root, metadata))
        elif path.name == PRECISION_MODEL:
            records.append(audit_precision_screen(path, root, metadata))
        elif path.name == DIRICHLET_MODEL:
            records.append(audit_dirichlet_likelihood(path, root, metadata))
        else:
            records.append(audit_categorical(path, root, metadata))
    native = runtime_receipt()
    if native.revision != source.revision or native.root != source.root:
        raise UpstreamError("Model audit executed a different admitted GNN source")
    if (
        initial
        != tuple(
            (path, sha256(path.read_bytes()).hexdigest())
            for path in sorted(model_dir.glob("*.md"))
        )
        or verify_source(root, "gnn") != source
    ):
        raise UpstreamError("GNN model set or admitted source changed during audit")
    return AllModelsAudit(
        AllModelsReport(source, native, tuple(record.report for record in records)),
        tuple(records),
    )
