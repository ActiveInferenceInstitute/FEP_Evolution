"""Rehashed negative controls at the portable switching evidence boundary."""

from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from synthesis.model_audit_receipt import SystemsReceipt
from synthesis.switching_acceptance import SwitchingReceipt, check_switching
from tests.receipt_fixtures import retain_json
from tests.test_systems_receipt import systems_output

__all__ = ["systems_output"]


@pytest.mark.parametrize(
    "change",
    [
        "wrong_source",
        "zero_calls",
        "bad_enumeration",
        "missing_histories",
        "wrong_epoch",
        "wrong_precision",
    ],
)
def test_rehashed_switching_sidecar_cannot_bypass_execution_or_science_contract(
    systems_output: tuple[Path, SystemsReceipt],
    change: Literal[
        "wrong_source",
        "zero_calls",
        "bad_enumeration",
        "missing_histories",
        "wrong_epoch",
        "wrong_precision",
    ],
) -> None:
    output, main = systems_output
    study = SwitchingReceipt.model_validate_json(
        (output / "switching/summary.json").read_bytes()
    )
    if change == "wrong_source":
        study = study.model_copy(update={"model_sha256": "0" * 64})
    elif change == "zero_calls":
        study = study.model_copy(
            update={
                "execution": study.execution.model_copy(update={"posterior_calls": 0})
            }
        )
    elif change == "bad_enumeration":
        study = study.model_copy(
            update={
                "summary": study.summary.model_copy(update={"enumeration_error": 0.01})
            }
        )
    elif change == "missing_histories":
        study = study.model_copy(
            update={
                "array_shapes": tuple(
                    (name, shape)
                    for name, shape in study.array_shapes
                    if name != "exact_histories"
                )
            }
        )
    elif change == "wrong_epoch":
        study = study.model_copy(update={"local_sources": ()})
    else:
        study = study.model_copy(
            update={
                "config": study.config.model_copy(update={"precision": (0.0, 1.0, 2.0)})
            }
        )
    digest = retain_json(output, "switching/summary.json", study)
    main = main.model_copy(
        update={"outputs": {**main.outputs, "switching/summary.json": digest}}
    )
    with pytest.raises((RuntimeError, ValidationError)):
        check_switching(output, main)


def test_actual_switching_archive_bytes_remain_in_outer_custody(
    systems_output: tuple[Path, SystemsReceipt],
) -> None:
    output, main = systems_output
    check_switching(output, main)
    path = output / "switching/arrays.npz"
    _ = path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(RuntimeError, match="artifact hash/path mismatch"):
        check_switching(output, main)
