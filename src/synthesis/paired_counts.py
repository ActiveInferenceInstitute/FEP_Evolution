"""Counts that the paired-survey prose and figures name, read from the witness."""

from typing import Final

from .paired_exit_survey import CASES, CAUSES, DOUBLE_MISS, PAIRS, REPORTS


def _observers() -> int:
    reads = {len(record) for record in PAIRS}
    if len(reads) != 1:
        raise ValueError("Every paired record must hold one read per observer")
    return reads.pop()


OBSERVERS: Final = _observers()
"""Reads per paired record, one per observer."""
MISSES: Final = sum(read == REPORTS.index("none") for read in PAIRS[DOUBLE_MISS])
"""Reads of the double-miss record that report no detected exit."""
MODELS: Final = len(CASES)
"""Observation models compared on the same paired-report law."""
CAUSES_OF_EXIT: Final = len(CAUSES)
"""Exit causes a positive read can certify."""
