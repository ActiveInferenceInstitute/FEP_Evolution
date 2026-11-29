"""Centralized paths helper for scripts/ thin orchestrators.

Provides canonical output, data and figures directories used by scripts so
all orchestrators write to the same locations.
"""

from __future__ import annotations

import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _ensure_dirs(output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "data"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)


def get_output_dir() -> str:
    out = os.path.join(ROOT, "output")
    _ensure_dirs(out)
    return out


def get_data_dir() -> str:
    out = get_output_dir()
    return os.path.join(out, "data")


def get_figure_dir() -> str:
    out = get_output_dir()
    return os.path.join(out, "figures")


def get_paths() -> tuple[str, str, str]:
    out = get_output_dir()
    return out, get_data_dir(), get_figure_dir()
