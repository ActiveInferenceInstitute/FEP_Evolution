from pathlib import Path

import numpy as np
import pytest

from src.synthesis.spm_reference import load_spm_reference

ROOT = Path(__file__).resolve().parents[1]


def test_pinned_reference_arrays_and_independent_saved_values():
    arrays = load_spm_reference(ROOT / "data/reference/DEM_Dendrites.mat")
    assert arrays["G"].shape == arrays["H"].shape == (20, 64)
    assert arrays["N"].item() == 128
    assert arrays["F"][0] == pytest.approx(-32290.83402916)
    assert arrays["F"][-1] - arrays["F"][0] == pytest.approx(7530.532494930339)
    assert not arrays["G"].flags.writeable
    assert np.any(np.diff(arrays["F"]) < 0)


def test_changed_reference_bytes_are_rejected(tmp_path):
    original = (ROOT / "data/reference/DEM_Dendrites.mat").read_bytes()
    changed = tmp_path / "changed.mat"
    changed.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA256"):
        load_spm_reference(changed)
