"""Observation channels and initial laws of the renormalization filter as a GNN file.

The two binary report channels and the three initial fine laws come only from the
authored file under ``models/`` via the pinned GNN extractor, with strict
probability validation and a byte binding. The generator that supplies the fine
dynamics, the block aggregation and the lifting stays in the renormalization
study; each generator is checked against the extracted tables before use.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final

import numpy as np
from pydantic import JsonValue

from .gnn_audit_observation import passive_model_fields
from .gnn_runtime import admitted_root
from .observation_sufficiency import STATE_COUNT
from .probability import FloatArray, ProbabilityError, probability, stochastic
from .renormalization import GeneratorRG
from .source_admission import UpstreamError
from .source_lineage import ROOT

MODELS: Final = ROOT / "models"
FILTER_MODEL: Final = "rg_filter_channel.md"
SEMANTICS: Final = "finite_categorical_observation_hmm"
RECORD_COUNT: Final = 2
STATIONARY_TOLERANCE: Final = 1e-12
"""Absolute bound matching the probability normalization check; a computed
stationary law carries rounding of order 1e-16 at small populations."""
FIELDS: Final = ("A", "A_hidden", "D", "D_block", "D_opposing")


@dataclass(frozen=True, slots=True)
class FilterChannelModel:
    """Extracted channels and initial laws with the source bytes and fingerprint."""

    file: str
    file_sha256: str
    identity: str
    block_channel: FloatArray
    hidden_channel: FloatArray
    stationary: FloatArray
    block_law: FloatArray
    opposing_law: FloatArray

    @property
    def tables(self) -> tuple[tuple[str, FloatArray], ...]:
        """Authored tables in file order, keyed by their GNN names."""
        return (
            ("A", self.block_channel),
            ("A_hidden", self.hidden_channel),
            ("D", self.stationary),
            ("D_block", self.block_law),
            ("D_opposing", self.opposing_law),
        )

    def check_generator(self, reduction: GeneratorRG) -> None:
        """Refuse a generator that does not match the authored channels and laws.

        The authored stationary law must equal the generator's within
        ``STATIONARY_TOLERANCE``, the rounding of a computed stationary law. The block
        channel must be constant on the generator's blocks, and the hidden channel
        must report the same law for every block, so it carries no block signal.
        """
        if not np.allclose(
            reduction.stationary, self.stationary, rtol=0, atol=STATIONARY_TOLERANCE
        ):
            raise ProbabilityError("authored stationary law differs from the generator")
        aggregation = reduction.aggregation
        membership = np.equal(aggregation, 1)
        if (
            aggregation.ndim != 2
            or aggregation.shape[1] != self.block_channel.shape[1]
            or not np.all(np.logical_or(np.equal(aggregation, 0), membership))
            or not np.all(np.equal(np.sum(membership, axis=0), 1))
            or not np.all(membership.any(axis=1))
        ):
            raise ProbabilityError("aggregation must define a nonempty partition")
        for block in range(aggregation.shape[0]):
            columns: FloatArray = self.block_channel[:, membership[block]]
            if not np.all(np.equal(columns, columns[:, :1])):
                raise ProbabilityError("block channel is not constant on the blocks")
        masked: FloatArray = self.hidden_channel @ reduction.lifting
        # The projection carries float64 roundoff. A zero absolute tolerance
        # keeps zero probabilities distinct from positive support.
        if masked.shape[1] < 2 or not np.allclose(
            masked, masked[:, :1], rtol=np.finfo(np.float64).eps, atol=0
        ):
            raise ProbabilityError("hidden channel carries block information")

    def summary(self) -> dict[str, JsonValue]:
        """Ledger of the extracted tables and the bytes they came from."""
        return {
            "file": self.file,
            "file_sha256": self.file_sha256,
            "table_identity": self.identity,
            **{name: values.tolist() for name, values in self.tables},
        }


def ledger_identity(ledger: Mapping[str, JsonValue]) -> str:
    """Recompute the table fingerprint from a retained ``summary`` ledger."""
    tables: list[tuple[str, FloatArray]] = []
    for name in FIELDS:
        if name not in ledger:
            raise ProbabilityError("filter model ledger lacks table " + name)
        tables.append((name, np.asarray(ledger[name], dtype=np.float64)))
    return _identity(tuple(tables))


def _identity(tables: tuple[tuple[str, FloatArray], ...]) -> str:
    digest = sha256()
    for name, values in tables:
        digest.update(name.encode())
        digest.update(str(values.shape).encode())
        digest.update(values.astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


def load_filter_model(
    name: str = FILTER_MODEL, *, models_dir: Path = MODELS, root: Path | None = None
) -> FilterChannelModel:
    """Extract the filter channels through the admitted GNN source, refusing edits."""
    path = models_dir / name
    if (
        Path(name).name != name
        or path.is_symlink()
        or not path.is_file()
        or path.resolve().parent != models_dir.resolve()
    ):
        raise UpstreamError("filter model must be a regular file under models/")
    before = sha256(path.read_bytes()).hexdigest()
    fields = passive_model_fields(
        path, admitted_root() if root is None else root, RECORD_COUNT
    )
    if sha256(path.read_bytes()).hexdigest() != before:
        raise UpstreamError("filter model changed during extraction")
    if sorted(fields) != sorted(FIELDS):
        raise UpstreamError(
            "Filter model requires exactly two channels and three initial laws"
        )
    block, hidden = (
        np.asarray(fields[key], dtype=np.float64) for key in ("A", "A_hidden")
    )
    laws = tuple(
        probability(np.asarray(fields[key], dtype=np.float64), name=key)
        for key in ("D", "D_block", "D_opposing")
    )
    for key, channel in (("A", block), ("A_hidden", hidden)):
        if channel.shape != (RECORD_COUNT, STATE_COUNT):
            raise UpstreamError(f"{key} must map four fine states to two reports")
        _ = stochastic(channel, name=key)
    if any(law.shape != (STATE_COUNT,) for law in laws):
        raise UpstreamError("Initial laws must cover the four fine states")
    tables = (
        ("A", block),
        ("A_hidden", hidden),
        ("D", laws[0]),
        ("D_block", laws[1]),
        ("D_opposing", laws[2]),
    )
    return FilterChannelModel(
        f"models/{name}", before, _identity(tables), block, hidden, *laws
    )
