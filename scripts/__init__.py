"""Make the `scripts` directory importable as a package for tests and internal imports.

This file is intentionally small; it ensures tests can `from scripts import paths` and
other modules. Keep this module minimal to avoid side effects during test collection.
"""

__all__ = [
    "paths",
]
