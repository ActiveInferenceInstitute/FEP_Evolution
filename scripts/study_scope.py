"""Inspect one retained evidence index offline, without updating its receipt."""

import argparse
from pathlib import Path

from pydantic import BaseModel, JsonValue, TypeAdapter

from synthesis.study_scope import StudyIndex, check_scope, read_receipt


class _Arguments(argparse.Namespace):
    receipt: Path = Path("receipt.json")
    historical: bool = False


class _IndexReceipt(BaseModel):
    success: bool
    local_sources: dict[str, str]
    outputs: dict[str, str]
    scope: StudyIndex


def describe(path: Path, *, historical: bool = False) -> str:
    """Inspect bindings only. Current-source acceptance requires check_receipt."""
    raw = read_receipt(path)
    fields = TypeAdapter(dict[str, JsonValue]).validate_json(raw)
    if (
        historical
        and fields.get("success") is True
        and ("scope" not in fields or isinstance(fields["scope"], str))
    ):
        return "Historical view. Per-study evidence is absent. No verification or upgrade performed."
    receipt = _IndexReceipt.model_validate_json(raw, strict=True)
    if not receipt.success:
        raise ValueError("Cannot inspect a failed reproduction as evidence")
    check_scope(receipt.scope, receipt.local_sources, receipt.outputs)
    return receipt.scope.model_dump_json(indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("receipt", type=Path)
    _ = parser.add_argument("--historical", action="store_true")
    args = parser.parse_args(namespace=_Arguments())
    print(describe(args.receipt, historical=args.historical))
