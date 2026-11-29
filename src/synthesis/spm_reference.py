"""Admit the pinned distributed SPM dendritic example as reference data only."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .probability import FloatArray

SPM_REVISION = "8bad2aac8c35b42cc6ea913250953928461a8a99"
SPM_DATA_SHA256 = "b3a2d0b0e402a0fc528cf540e7aa0fdeed0204f7d9e7d8bf33ea6222e242bf6b"
SPM_DATA_URL = (
    "https://raw.githubusercontent.com/spm/spm/"
    + SPM_REVISION
    + "/toolbox/DEM/DEM_Dendrites.mat"
)


def load_spm_reference(path: Path) -> dict[str, FloatArray]:
    """Verify raw source bytes before admitting finite numeric reference arrays."""
    if sha256(path.read_bytes()).hexdigest() != SPM_DATA_SHA256:
        raise ValueError("SPM reference data SHA256 does not match pinned source")
    raw = loadmat(path, variable_names=["G", "H", "F", "N"], spmatrix=False)
    shapes = {"G": (20, 64), "H": (20, 64), "F": (64,), "N": (1,)}
    arrays: dict[str, FloatArray] = {}
    for name, shape in shapes.items():
        value = np.array(raw[name], dtype=np.float64, copy=True)
        if name in {"F", "N"}:
            value = value.reshape(-1)
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError("Invalid SPM reference array: " + name)
        value.flags.writeable = False
        arrays[name] = value
    contacts = arrays["G"]
    if np.any(contacts < 1) or np.any(contacts > 5) or np.any(contacts % 1):
        raise ValueError("SPM reference contacts must be pool indices 1..5")
    if arrays["N"].item() != 128:
        raise ValueError("Unexpected SPM reference sample count")
    return arrays
