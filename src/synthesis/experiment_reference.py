"""The experiment's Bayes reference tables as an authored GNN file.

The prior and the binary report likelihood on which the experiment compares its
selection map, free energy and evidence bound with Bayes come only from
``models/bayes_reference.md`` through the pinned GNN extractor, with strict
probability validation and a byte binding. The experiment evaluates its closed-form
Bayes update on these tables. The native posterior of the same tables differs from
that update in the last bit, which would move the retained selection error from zero
to a rounding residue, so the checks keep the closed form; the all-model audit
conditions the tables natively against direct Bayes.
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
from .gnn_runtime import admitted_root
from .probability import FloatArray, ProbabilityError, probability, stochastic
from .source_admission import UpstreamError
from .source_lineage import ROOT

MODELS: Final = ROOT / "models"
REFERENCE_MODEL: Final = "bayes_reference.md"
REFERENCE_RECORD: Final = "reference-tables.json"
"""Retained ledger of the authored tables behind the experiment's identity checks."""
SEMANTICS: Final = "finite_categorical_observation_hmm"
STATE_COUNT: Final = 2
REPORT_COUNT: Final = 2
REFERENCE_REPORT: Final = 0
"""Index of the report the identity checks condition on."""
FIELDS: Final = ("A", "D")


@dataclass(frozen=True, slots=True)
class ReferenceTables:
    """Extracted prior and report likelihood with the source bytes."""

    file: str
    file_sha256: str
    identity: str
    likelihood: FloatArray
    prior: FloatArray

    @property
    def report_likelihood(self) -> FloatArray:
        """Likelihood of the reference report under each state."""
        row: FloatArray = np.asarray(
            np.take(self.likelihood, [REFERENCE_REPORT], axis=0).squeeze(axis=0),
            dtype=np.float64,
        )
        return row

    def summary(self) -> dict[str, JsonValue]:
        """Ledger of the extracted tables and the bytes they came from."""
        return {
            "file": self.file,
            "file_sha256": self.file_sha256,
            "table_identity": self.identity,
            "A": self.likelihood.tolist(),
            "D": self.prior.tolist(),
        }

    def check_record(self, record: object) -> None:
        """Refuse a retained ledger that is not this model's own, bytes and tables."""
        if record != self.summary():
            raise ProbabilityError(
                "retained reference tables differ from the authored model"
            )


def _identity(likelihood: FloatArray, prior: FloatArray) -> str:
    digest = sha256()
    for name, values in (("A", likelihood), ("D", prior)):
        digest.update(name.encode())
        digest.update(str(values.shape).encode())
        digest.update(values.astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


def _tables(
    fields: Mapping[str, object], file_sha256: str, name: str
) -> ReferenceTables:
    if sorted(fields) != sorted(FIELDS):
        raise UpstreamError(
            "Reference model requires exactly the report likelihood and prior"
        )
    likelihood = stochastic(np.asarray(fields["A"], dtype=np.float64), name="A")
    prior = probability(np.asarray(fields["D"], dtype=np.float64), name="D")
    if likelihood.shape != (REPORT_COUNT, STATE_COUNT) or prior.shape != (STATE_COUNT,):
        raise UpstreamError("Reference tables must map the states to the reports")
    return ReferenceTables(
        f"models/{name}", file_sha256, _identity(likelihood, prior), likelihood, prior
    )


def parse_reference_source(source: str) -> ReferenceTables:
    """Read the authored tables from model text without any GNN runtime.

    Acceptance replays retained evidence without an upstream checkout, so it reads
    the tables from the digest-bound text. Each name must appear exactly once in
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
    return _tables(found, sha256(source.encode()).hexdigest(), REFERENCE_MODEL)


def load_reference_tables(
    name: str = REFERENCE_MODEL,
    *,
    models_dir: Path = MODELS,
    root: Path | None = None,
) -> ReferenceTables:
    """Extract the reference tables through the admitted GNN source, refusing edits."""
    path = models_dir / name
    if (
        Path(name).name != name
        or path.is_symlink()
        or not path.is_file()
        or path.resolve().parent != models_dir.resolve()
    ):
        raise UpstreamError("reference model must be a regular file under models/")
    before = sha256(path.read_bytes()).hexdigest()
    fields = passive_model_fields(
        path,
        admitted_root() if root is None else root,
        REPORT_COUNT,
        states=STATE_COUNT,
        timesteps=1,
    )
    if sha256(path.read_bytes()).hexdigest() != before:
        raise UpstreamError("reference model changed during extraction")
    return _tables(fields, before, name)
