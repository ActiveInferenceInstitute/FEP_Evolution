"""The inherited controller type that the ecosystem configuration initialises."""

import re
from typing import Final

from .ecosystem_config import EcosystemConfig

FOCAL_TYPE_FIELD: Final = re.compile(r"initial_type(\d+)_count")
RESOURCE_FIELD: Final = re.compile(r"initial_resource\w*")


def focal_type() -> int:
    """Index of the type whose count the ecosystem configuration initialises."""
    found = [
        int(match[1])
        for name in EcosystemConfig.model_fields
        if (match := FOCAL_TYPE_FIELD.fullmatch(name)) is not None
    ]
    if len(found) != 1:
        raise ValueError("The ecosystem configuration must initialise one type count")
    return found[0]


def baseline_type(types: int) -> int:
    """Index of the one inherited type that is not the focal type."""
    others = sorted(set(range(types)) - {focal_type()})
    if focal_type() >= types or len(others) != 1:
        raise ValueError("The design must have exactly one baseline type")
    return others[0]


def focal_label() -> str:
    """Name of the focal type in a figure label, from its configuration index."""
    return f"type {focal_type()}"


def resource_coordinates() -> int:
    """Resource coordinates of the census state, one per initialised resource field."""
    return sum(
        RESOURCE_FIELD.fullmatch(name) is not None
        for name in EcosystemConfig.model_fields
    )
