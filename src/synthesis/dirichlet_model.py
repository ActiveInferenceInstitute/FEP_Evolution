"""Dirichlet likelihood learning as an authored GNN file.

The initial concentrations of the learner of the experiment's cue likelihood come
only from ``models/dirichlet_likelihood.md``. The pinned extractor reads the file
under strict validation and a byte binding. The study then updates those
concentrations with the exact conjugate count update; the pinned runner has no
Dirichlet update, so the counting is algebra on the extracted table and the
all-model audit exercises the native normalization of its columns. The
configuration may still state the concentration, but the study refuses it when it
disagrees with the file.
"""

import json
from hashlib import sha256
from pathlib import Path
from typing import ClassVar, Final, Protocol, cast, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

from .gnn_runtime import admitted_root
from .probability import FloatArray, ProbabilityError
from .source_admission import UpstreamError, verify_source
from .source_lineage import ROOT
from .study import StudyConfig
from .synaptic_config import Value
from .upstream import extractor_module

__all__ = [
    "DIRICHLET_MODEL",
    "DIRICHLET_OBSERVATIONS",
    "DIRICHLET_STATES",
    "LEARNING_RECORD",
    "DirichletLayout",
    "load_dirichlet_layout",
    "parse_dirichlet_source",
]

MODELS: Final = ROOT / "models"
DIRICHLET_MODEL: Final = "dirichlet_likelihood.md"
LEARNING_RECORD: Final = "learning-model.json"
"""Retained ledger of the authored concentrations behind the cue learner."""
TABLES: Final = ("pA",)
"""Authored tables in file order; the file may state no others."""
DISAGREEMENT: Final = "configuration concentration differs from the authored model"
DIRICHLET_STATES: Final = 2
DIRICHLET_OBSERVATIONS: Final = 2


class DirichletLayout(BaseModel):
    """Authored initial concentrations, outcome axis first, state axis second."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False
    )
    pA: tuple[tuple[float, float], tuple[float, float]]

    @model_validator(mode="after")
    def validate_layout(self) -> "DirichletLayout":
        """Require finite positive concentrations."""
        if any(value <= 0 for row in self.pA for value in row):
            raise ProbabilityError("Dirichlet concentrations must be positive")
        return self

    @property
    def concentrations(self) -> FloatArray:
        """Initial concentrations as an array with axes (outcome, state)."""
        values: FloatArray = np.array(self.pA, dtype=np.float64)
        return values

    def check_carrier(self, likelihood: FloatArray) -> None:
        """Refuse a learner whose shape is not that of the likelihood it learns."""
        if self.concentrations.shape != likelihood.shape:
            raise ProbabilityError(
                "authored concentrations do not match the likelihood being learned"
            )

    def check_config(self, config: StudyConfig) -> None:
        """Refuse a configuration that states a concentration the file does not."""
        if any(
            value != config.dirichlet_concentration for row in self.pA for value in row
        ):
            raise ProbabilityError(DISAGREEMENT)

    def ledger(self, file_sha256: str) -> dict[str, JsonValue]:
        """Retained record of the authored values and the bytes they came from."""
        return {
            "file": f"models/{DIRICHLET_MODEL}",
            "file_sha256": file_sha256,
            "pA": [list(row) for row in self.pA],
        }

    def check_record(self, record: object, file_sha256: str) -> None:
        """Refuse a retained ledger that is not this model's own, bytes and values."""
        if record != self.ledger(file_sha256):
            raise ProbabilityError(
                "retained Dirichlet ledger differs from the authored model"
            )


def parse_dirichlet_source(source: str) -> DirichletLayout:
    """Read the authored table from model text without any GNN runtime.

    The table must appear exactly once in the InitialParameterization section and
    must be valid JSON; no other name may appear there.
    """
    section = source.split("## InitialParameterization", 1)
    if len(section) != 2:
        raise ProbabilityError("model lacks an InitialParameterization section")
    found: dict[str, object] = {}
    for line in section[1].split("\n## ", 1)[0].splitlines():
        name, separator, value = line.partition("=")
        if not separator or not name.strip():
            continue
        key = name.strip()
        if key in found:
            raise ProbabilityError(f"duplicate authored parameter: {key}")
        try:
            found[key] = cast(object, json.loads(value))
        except json.JSONDecodeError as error:
            raise ProbabilityError(
                f"authored parameter is not a table: {key}"
            ) from error
    if sorted(found) != sorted(TABLES):
        raise ProbabilityError("Dirichlet model requires exactly the table pA")
    return DirichletLayout.model_validate(found)


class _Parsed(Protocol):
    model_kind: str
    passive_model: bool
    num_control_factors: int
    num_states: int
    num_observations: int
    initial_parameterization: dict[str, Value]


@runtime_checkable
class _Extractor(Protocol):
    def extract_pomdp_from_file(
        self,
        path: Path,
        *,
        strict_validation: bool,
        strict_probabilities: bool,
        on_error: str,
        insert_default_c: bool,
    ) -> _Parsed | None: ...


def load_dirichlet_layout(
    name: str = DIRICHLET_MODEL,
    *,
    models_dir: Path = MODELS,
    root: Path | None = None,
) -> tuple[DirichletLayout, str]:
    """Extract the authored values through the admitted GNN source, refusing edits."""
    path = models_dir / name
    if (
        Path(name).name != name
        or path.is_symlink()
        or not path.is_file()
        or path.resolve().parent != models_dir.resolve()
    ):
        raise UpstreamError("Dirichlet model must be a regular file under models/")
    before = sha256(path.read_bytes()).hexdigest()
    source = verify_source(admitted_root() if root is None else root, "gnn")
    with extractor_module(source) as extractor:
        if not isinstance(extractor, _Extractor):
            raise UpstreamError("GNN extractor entry point unavailable")
        parsed = extractor.extract_pomdp_from_file(
            path,
            strict_validation=True,
            strict_probabilities=True,
            on_error="raise",
            insert_default_c=False,
        )
    if sha256(path.read_bytes()).hexdigest() != before:
        raise UpstreamError("Dirichlet model changed during extraction")
    if (
        parsed is None
        or parsed.model_kind != "discrete"
        or not parsed.passive_model
        or parsed.num_control_factors != 0
        or (parsed.num_states, parsed.num_observations)
        != (DIRICHLET_STATES, DIRICHLET_OBSERVATIONS)
    ):
        raise UpstreamError("Dirichlet GNN model has inconsistent semantics")
    if sorted(parsed.initial_parameterization) != sorted(TABLES):
        raise UpstreamError("Dirichlet model requires exactly the table pA")
    return DirichletLayout.model_validate(parsed.initial_parameterization), before
