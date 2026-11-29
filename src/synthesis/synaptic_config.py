"""Strict configuration for an independent finite-phase synaptic reconstruction."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .probability import FloatArray, ProbabilityError

type Value = str | float | int | None | list["Value"] | dict[str, "Value"]


type JSONValue = str | float | int | list["JSONValue"] | dict[str, "JSONValue"]


@dataclass(frozen=True, slots=True)
class FilterResult:
    beliefs: FloatArray
    logscore: float
    expected_squared_residual: FloatArray


@dataclass(frozen=True, slots=True)
class SynapticStudyResult:
    arrays: dict[str, FloatArray]
    summary: dict[str, JSONValue]


class SynapticConfig(BaseModel):
    """Predeclared paired design; no seed selection or monotonicity constraint."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True, allow_inf_nan=False
    )
    seed: int = Field(default=4107, ge=0)
    pools: Literal[5] = 5
    contacts_per_pool: Literal[4] = 4
    cycles: int = Field(default=64, ge=2, le=256)
    time_samples: int = Field(default=120, ge=5, le=1024)
    waves: int = Field(default=2, ge=1, le=10)
    replicates: int = Field(default=4, ge=2, le=64)
    bump_concentration: float = Field(default=2.0, gt=0, le=20)
    observation_sd: float = Field(default=0.25, gt=0, le=10)
    gamma_shape: float = Field(default=2.0, gt=0, le=100)
    gamma_rate: float = Field(default=2.0, gt=0, le=100)
    screening_low_precision: float = Field(default=0.5, gt=0, le=100)
    screening_high_precision: float = Field(default=8.0, gt=0, le=100)
    screening_threshold: float = Field(default=0.5, gt=0, lt=1)

    @model_validator(mode="after")
    def validate_design(self) -> Self:
        """Require resolvable waves and ordered screening hypotheses."""
        if self.waves * self.pools >= self.time_samples:
            raise ProbabilityError("time samples must exceed wave count times pools")
        if self.screening_low_precision >= self.screening_high_precision:
            raise ProbabilityError("screening high precision must exceed low precision")
        return self


def load_synaptic_config(path: Path) -> SynapticConfig:
    """Read the strict JSON configuration without a fallback on malformed input."""
    return SynapticConfig.model_validate_json(path.read_bytes())


class SynapticLayout(BaseModel):
    """Structural values parsed from GNN and consumed by the Gaussian adapter."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False
    )
    expected_contacts: tuple[int, ...] = Field(min_length=20, max_length=20)
    phase_angles: tuple[float, float, float, float, float]
    D: tuple[float, float, float, float, float]

    @model_validator(mode="after")
    def validate_layout(self) -> Self:
        import numpy as np

        from .probability import probability

        if self.expected_contacts != tuple(i // 4 for i in range(20)):
            raise ProbabilityError(
                "GNN contact layout must retain five ordered four-contact segments"
            )
        if not np.allclose(
            self.phase_angles, 2 * np.pi * np.arange(5) / 5, rtol=0, atol=1e-14
        ):
            raise ProbabilityError("GNN phases must specify five equally spaced angles")
        _ = probability(self.D)
        return self


def parse_authored_layout(source: str) -> SynapticLayout:
    """Read the authored layout lists from model source without any GNN runtime.

    Acceptance replays retained evidence without an upstream checkout, so it reads
    the three lists from the digest-bound model text itself. Every list must appear
    exactly once in the InitialParameterization section and must be valid JSON.
    """
    section = source.split("## InitialParameterization", 1)
    if len(section) != 2:
        raise ProbabilityError("model lacks an InitialParameterization section")
    body = section[1].split("\n## ", 1)[0]
    found: dict[str, object] = {}
    for line in body.splitlines():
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
    return SynapticLayout.model_validate(found)


def load_synaptic_layout(path: Path | None = None) -> tuple[SynapticLayout, str]:
    """Actually parse pinned GNN sections; Gaussian emission semantics remain local.

    The upstream categorical extractor is used only for authored parameters, not
    to validate or execute Gaussian likelihoods as categorical A matrices.
    """
    import os
    from hashlib import sha256
    from typing import Protocol, runtime_checkable

    from .source_admission import UpstreamError, verify_source
    from .upstream import extractor_module

    class Parsed(Protocol):
        initial_parameterization: dict[str, Value]

    @runtime_checkable
    class Extractor(Protocol):
        def extract_pomdp_from_file(
            self,
            path: Path,
            *,
            strict_validation: bool,
            on_error: str,
            insert_default_c: bool,
        ) -> Parsed | None: ...

    root = os.environ.get("GNN_ROOT")
    if root is None:
        raise UpstreamError("Synaptic GNN source parsing requires GNN_ROOT")
    if path is None:
        path = Path(__file__).resolve().parents[2] / "models/synaptic_sequence.md"
    source = verify_source(root, "gnn")
    with extractor_module(source) as extractor:
        if not isinstance(extractor, Extractor):
            raise UpstreamError("GNN extractor entry point unavailable")
        parsed = extractor.extract_pomdp_from_file(
            path, strict_validation=False, on_error="raise", insert_default_c=False
        )
        if parsed is None:
            raise UpstreamError("GNN synaptic model did not parse")
        layout = SynapticLayout.model_validate(parsed.initial_parameterization)
    return layout, sha256(path.read_bytes()).hexdigest()
