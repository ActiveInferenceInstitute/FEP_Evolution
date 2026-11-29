"""The comparison arms of the switching study as an authored GNN file.

The cue likelihood of the greedy comparator for each physical reliability, its reset
prior and the two habits of the cue-blind comparators come only from
``models/switching_comparator.md`` through the pinned GNN extractor, with strict
probability validation and a byte binding. The greedy comparator's posterior over
the mismatch coordinate is the native GNN posterior of that prior and likelihood. A
cue-blind policy is the mixture of the two authored habits at the study's switch
rate, built by one function for the design, its refinement and its controls.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final, cast

import numpy as np
from pydantic import JsonValue

from .gnn_audit_observation import passive_model_fields
from .gnn_audit_types import execution_count, execution_delta
from .gnn_runtime import ModelExecution, admitted_root, condition_loglikelihood
from .probability import FloatArray, ProbabilityError, probability, stochastic
from .source_admission import UpstreamError
from .source_lineage import ROOT
from .switching_config import SwitchingConfig

MODELS: Final = ROOT / "models"
COMPARATOR_MODEL: Final = "switching_comparator.md"
SEMANTICS: Final = "finite_categorical_observation_hmm"
STATE_COUNT: Final = 2
CUE_COUNT: Final = 2
ACTION_COUNT: Final = 2
WORLD_PREFIX: Final = "A_world"
HABITS: Final = ("E_stay", "E_switch")
"""The two cue-blind habits, never switching and always switching."""


def blind_kernel(habits: FloatArray, rate: float) -> FloatArray:
    """Cue-blind policy (cue by action) mixing the two habits at switch rate ``rate``.

    Both cues read the same row, so the policy carries no cue information. Rates
    outside [0, 1] are refused rather than clipped.
    """
    if habits.shape != (2, ACTION_COUNT) or not 0.0 <= rate <= 1.0:
        raise ProbabilityError(
            "blind policy needs the stay and switch habits and a rate in [0, 1]"
        )
    stay: FloatArray = np.take(habits, [0], axis=0).squeeze(axis=0)
    switch: FloatArray = np.take(habits, [1], axis=0).squeeze(axis=0)
    row: FloatArray = (1 - rate) * stay + rate * switch
    return np.tile(row, (CUE_COUNT, 1))


@dataclass(frozen=True, slots=True)
class ComparatorModel:
    """Extracted cue likelihoods, reset prior and habits with the source bytes."""

    file: str
    file_sha256: str
    identity: str
    likelihoods: FloatArray
    prior: FloatArray
    habits: FloatArray

    @property
    def worlds(self) -> int:
        """Number of authored physical worlds."""
        return self.likelihoods.shape[0]

    @property
    def reliabilities(self) -> FloatArray:
        """Probability that the cue reports the mismatch coordinate, per world."""
        diagonal: FloatArray = np.array(
            [self.likelihoods.item(world, 0, 0) for world in range(self.worlds)]
        )
        return diagonal

    def check_config(self, config: SwitchingConfig) -> None:
        """Refuse a design with a world reliability the file does not author."""
        authored = {self.reliabilities.item(w) for w in range(self.worlds)}
        if any(value not in authored for value in config.world_reliability):
            raise ProbabilityError(
                "switching world reliability is not an authored comparator world"
            )

    def native_beliefs(self) -> tuple[FloatArray, ModelExecution]:
        """Native posterior of the reset prior for every world and cue.

        Axes are (world, cue, mismatch state). The second value is the completed
        native call delta of this model alone.
        """
        before = execution_count(self.file_sha256)
        beliefs: FloatArray = np.zeros((self.worlds, CUE_COUNT, STATE_COUNT))
        for world in range(self.worlds):
            for cue in range(CUE_COUNT):
                world_table: FloatArray = np.take(
                    self.likelihoods, [world], axis=0
                ).squeeze(axis=0)
                row: FloatArray = np.take(world_table, [cue], axis=0).squeeze(axis=0)
                logs: FloatArray = np.full_like(row, -np.inf)
                _ = np.log(row, out=logs, where=row > 0)
                beliefs[world, cue], _ = condition_loglikelihood(
                    self.prior, logs, self.file_sha256
                )
        return beliefs, execution_delta(before)

    def summary(self) -> dict[str, JsonValue]:
        """Ledger of the extracted tables and the bytes they came from."""
        return ledger_of(self.file_sha256, self.likelihoods, self.prior, self.habits)


def ledger_of(
    file_sha256: str, likelihoods: FloatArray, prior: FloatArray, habits: FloatArray
) -> dict[str, JsonValue]:
    """Retained record of the authored tables, recomputable from the file text."""
    return {
        "file": f"models/{COMPARATOR_MODEL}",
        "file_sha256": file_sha256,
        "table_identity": _identity(likelihoods, prior, habits),
        "likelihoods": likelihoods.tolist(),
        "D": prior.tolist(),
        "habits": habits.tolist(),
    }


def _identity(likelihoods: FloatArray, prior: FloatArray, habits: FloatArray) -> str:
    digest = sha256()
    for values in (likelihoods, prior, habits):
        digest.update(str(values.shape).encode())
        digest.update(values.astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


def _tables(fields: Mapping[str, object]) -> tuple[FloatArray, FloatArray, FloatArray]:
    names = sorted(name for name in fields if name.startswith(WORLD_PREFIX))
    expected = [f"{WORLD_PREFIX}{index}" for index in range(len(names))]
    if (
        not names
        or names != expected
        or sorted(fields) != sorted([*names, "D", *HABITS])
    ):
        raise UpstreamError(
            "Comparator model requires consecutive worlds, a prior and the stay and switch habits"
        )
    likelihoods: FloatArray = np.stack(
        [np.asarray(fields[name], dtype=np.float64) for name in names]
    )
    prior = probability(np.asarray(fields["D"], dtype=np.float64), name="D")
    habits: FloatArray = np.stack(
        [
            probability(np.asarray(fields[name], dtype=np.float64), name=name)
            for name in HABITS
        ]
    )
    if (
        prior.shape != (STATE_COUNT,)
        or habits.shape != (2, ACTION_COUNT)
        or likelihoods.shape[1:] != (CUE_COUNT, STATE_COUNT)
    ):
        raise UpstreamError(
            "Comparator tables must map each mismatch state to each cue"
        )
    for index in range(likelihoods.shape[0]):
        table: FloatArray = np.take(likelihoods, [index], axis=0).squeeze(axis=0)
        _ = stochastic(table, name=names[index])
        flipped: FloatArray = np.flip(table, axis=(0, 1))
        if not np.array_equal(table, flipped):
            raise ProbabilityError("comparator cue likelihoods must be symmetric")
    return likelihoods, prior, habits


def parse_comparator_source(source: str) -> ComparatorModel:
    """Read the authored tables from model text without any GNN runtime.

    Acceptance replays retained evidence without an upstream checkout, so it reads
    the tables from the digest-bound text. Every name must appear exactly once in
    the InitialParameterization section and must be valid JSON.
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
    likelihoods, prior, habits = _tables(found)
    digest = sha256(source.encode()).hexdigest()
    return ComparatorModel(
        f"models/{COMPARATOR_MODEL}",
        digest,
        _identity(likelihoods, prior, habits),
        likelihoods,
        prior,
        habits,
    )


def load_comparator_model(
    name: str = COMPARATOR_MODEL,
    *,
    models_dir: Path = MODELS,
    root: Path | None = None,
) -> ComparatorModel:
    """Extract the comparators through the admitted GNN source, refusing byte changes."""
    path = models_dir / name
    if (
        Path(name).name != name
        or path.is_symlink()
        or not path.is_file()
        or path.resolve().parent != models_dir.resolve()
    ):
        raise UpstreamError("comparator model must be a regular file under models/")
    before = sha256(path.read_bytes()).hexdigest()
    fields = passive_model_fields(
        path,
        admitted_root() if root is None else root,
        CUE_COUNT,
        states=STATE_COUNT,
        timesteps=1,
    )
    if sha256(path.read_bytes()).hexdigest() != before:
        raise UpstreamError("comparator model changed during extraction")
    likelihoods, prior, habits = _tables(fields)
    return ComparatorModel(
        f"models/{name}",
        before,
        _identity(likelihoods, prior, habits),
        likelihoods,
        prior,
        habits,
    )
