"""Evidential roles for print and screen, independent of the available inks."""

from typing import Final, NamedTuple

INK: Final = "#161616"
MUTED: Final = "#494949"
RULE: Final = "#D0D0D0"
PAPER: Final = "#FFFFFF"
SHADE: Final = "#F4F4F4"


class RoleStyle(NamedTuple):
    """Shape, line and hatch identify a role even when inks coincide."""

    color: str
    linestyle: str
    marker: str
    hatch: str


PROCESS: Final = RoleStyle("#9B2626", "--", "s", "///")
REFERENCE: Final = RoleStyle(INK, "-", "o", "")
MODEL: Final = RoleStyle(INK, "-.", "^", "xx")
ANALYST: Final = RoleStyle(INK, ":", "D", "..")
