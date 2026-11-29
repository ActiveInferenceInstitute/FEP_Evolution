"""Gamma precision hyperparameters and the precision screen as an authored GNN file.

The initial Gamma shape and rate of every channel, the two precision hypotheses of
the screen and the screen's prior come only from ``models/synaptic_precision.md``.
The pinned extractor reads the file under strict validation and a byte binding;
acceptance, which replays retained evidence without an upstream checkout, reads the
same four lists from the digest-bound text. The configuration may still state these
values, but the study refuses it when it disagrees with the file.
"""

import json
from hashlib import sha256
from pathlib import Path
from typing import ClassVar, Final, Protocol, cast, runtime_checkable

from pydantic import BaseModel, ConfigDict, model_validator

from .gnn_runtime import admitted_root
from .probability import ProbabilityError, probability
from .source_admission import UpstreamError, verify_source
from .source_lineage import ROOT
from .synaptic_config import JSONValue, SynapticConfig, Value
from .upstream import extractor_module

__all__ = [
    "PRECISION_MODEL",
    "SCREEN_OBSERVATIONS",
    "SCREEN_STATES",
    "PrecisionLayout",
    "load_precision_layout",
    "parse_precision_source",
    "screen_identity",
]

MODELS: Final = ROOT / "models"
PRECISION_MODEL: Final = "synaptic_precision.md"
TABLES: Final = ("precision_hypothesis", "D", "gamma_shape", "gamma_rate")
"""Authored tables in file order; the file may state no others."""
DISAGREEMENT: Final = "configuration precision values differ from the authored model"
SCREEN_STATES: Final = 2
SCREEN_OBSERVATIONS: Final = 1


class PrecisionLayout(BaseModel):
    """Authored hypotheses, screen prior and initial Gamma hyperparameters."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False
    )
    precision_hypothesis: tuple[float, float]
    D: tuple[float, float]
    gamma_shape: tuple[float]
    gamma_rate: tuple[float]

    @model_validator(mode="after")
    def validate_layout(self) -> "PrecisionLayout":
        """Require ordered positive hypotheses, a simplex prior and positive Gamma."""
        low, high = self.precision_hypothesis
        if not 0 < low < high:
            raise ProbabilityError("screen hypotheses must be positive and increasing")
        _ = probability(self.D, name="screen prior")
        if self.gamma_shape[0] <= 0 or self.gamma_rate[0] <= 0:
            raise ProbabilityError("Gamma shape and rate must be positive")
        return self

    @property
    def shape(self) -> float:
        """Initial Gamma shape of each channel precision."""
        return self.gamma_shape[0]

    @property
    def rate(self) -> float:
        """Initial Gamma rate of each channel precision."""
        return self.gamma_rate[0]

    def check_config(self, config: SynapticConfig) -> None:
        """Refuse a configuration that states values the authored file does not."""
        stated = (
            (config.screening_low_precision, self.precision_hypothesis[0]),
            (config.screening_high_precision, self.precision_hypothesis[1]),
            (config.gamma_shape, self.shape),
            (config.gamma_rate, self.rate),
        )
        if any(configured != authored for configured, authored in stated):
            raise ProbabilityError(DISAGREEMENT)

    def ledger(self, file_sha256: str) -> dict[str, JSONValue]:
        """Retained record of the authored values and the bytes they came from."""
        return {
            "file": f"models/{PRECISION_MODEL}",
            "file_sha256": file_sha256,
            "precision_hypothesis": list(self.precision_hypothesis),
            "D": list(self.D),
            "gamma_shape": self.shape,
            "gamma_rate": self.rate,
        }


def screen_identity(file_sha256: str, samples: int) -> str:
    """Native-call fingerprint of the screen: the file bytes and the sample count."""
    return sha256(
        file_sha256.encode()
        + b"conditional_precision_screen_v2"
        + str(samples).encode()
    ).hexdigest()


def parse_precision_source(source: str) -> PrecisionLayout:
    """Read the authored lists from model text without any GNN runtime.

    Every list must appear exactly once in the InitialParameterization section and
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
                f"authored parameter is not a list: {key}"
            ) from error
    if sorted(found) != sorted(TABLES):
        raise ProbabilityError(
            "precision model requires exactly the hypotheses, prior and Gamma values"
        )
    return PrecisionLayout.model_validate(found)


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


def load_precision_layout(
    name: str = PRECISION_MODEL,
    *,
    models_dir: Path = MODELS,
    root: Path | None = None,
) -> tuple[PrecisionLayout, str]:
    """Extract the authored values through the admitted GNN source, refusing edits."""
    path = models_dir / name
    if (
        Path(name).name != name
        or path.is_symlink()
        or not path.is_file()
        or path.resolve().parent != models_dir.resolve()
    ):
        raise UpstreamError("precision model must be a regular file under models/")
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
        raise UpstreamError("precision model changed during extraction")
    if (
        parsed is None
        or parsed.model_kind != "discrete"
        or not parsed.passive_model
        or parsed.num_control_factors != 0
        or (parsed.num_states, parsed.num_observations)
        != (SCREEN_STATES, SCREEN_OBSERVATIONS)
    ):
        raise UpstreamError("Precision GNN model has inconsistent semantics")
    if sorted(parsed.initial_parameterization) != sorted(TABLES):
        raise UpstreamError(
            "precision model requires exactly the hypotheses, prior and Gamma values"
        )
    return PrecisionLayout.model_validate(parsed.initial_parameterization), before
