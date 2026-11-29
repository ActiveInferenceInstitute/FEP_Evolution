"""The synthetic clonal forager as an authored, hash-checked GNN model.

The agent's A, B, C and D come only from the authored file under ``models/`` via
the pinned GNN extractor, with the same strict validation as every other model.
The ensemble study may override the cue likelihood alone; each override is
checked against the extracted base so B, C and D cannot drift from the file.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final

import numpy as np
from pydantic import JsonValue

from .active_inference import CategoricalModel
from .gnn_runtime import admitted_root, model_identity
from .probability import FloatArray, ProbabilityError
from .source_admission import UpstreamError
from .source_lineage import ROOT
from .upstream import load_gnn_model

MODELS: Final = ROOT / "models"
FORAGER_MODEL: Final = "biological_forager.md"


@dataclass(frozen=True, slots=True)
class ForagerModel:
    """Extracted agent tables with the source bytes and table fingerprint."""

    file: str
    file_sha256: str
    identity: str
    model: CategoricalModel

    def with_cue_strength(self, strength: float) -> CategoricalModel:
        """Mix the extracted cue likelihood toward uniform; B, C and D stay fixed.

        Strength one returns the authored likelihood and strength zero an
        uninformative cue. The result is refused unless its transition,
        preference and prior tables equal the extracted file tables.
        """
        if not np.isfinite(strength) or not 0 <= strength <= 1:
            raise ProbabilityError("cue strength must lie in [0, 1]")
        base = self.model
        likelihood: FloatArray = strength * base.A + (1 - strength) / base.A.shape[0]
        derived = CategoricalModel(likelihood, base.B, base.C, base.D)
        if (
            not np.array_equal(derived.B, base.B)
            or not np.array_equal(derived.D, base.D)
            or not np.allclose(derived.C, base.C, rtol=0, atol=1e-15)
        ):
            raise ProbabilityError("cue override changed tables owned by the file")
        return derived

    def summary(self) -> dict[str, JsonValue]:
        """Ledger of the extracted tables and the bytes they came from."""
        return {
            "file": self.file,
            "file_sha256": self.file_sha256,
            "table_identity": self.identity,
            "A": self.model.A.tolist(),
            "B": self.model.B.tolist(),
            "C": self.model.C.tolist(),
            "D": self.model.D.tolist(),
        }


def load_forager_model(
    name: str = FORAGER_MODEL, *, models_dir: Path = MODELS, root: Path | None = None
) -> ForagerModel:
    """Extract the forager through the admitted GNN source, refusing byte changes."""
    path = models_dir / name
    if (
        Path(name).name != name
        or path.is_symlink()
        or not path.is_file()
        or path.resolve().parent != models_dir.resolve()
    ):
        raise UpstreamError("forager model must be a regular file under models/")
    before = sha256(path.read_bytes()).hexdigest()
    model = load_gnn_model(path, admitted_root() if root is None else root)
    if sha256(path.read_bytes()).hexdigest() != before:
        raise UpstreamError("forager model changed during extraction")
    return ForagerModel(f"models/{name}", before, model_identity(model), model)
