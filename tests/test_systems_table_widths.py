"""Generated manuscript tables reserve enough width for their longest labels."""

from synthesis.ecosystem_passage import PASSAGE_PROTOCOLS
from synthesis.systems_report import PASSAGE_TABLE_SEPARATOR


def _relative_widths(separator: str) -> list[float]:
    cells = separator.strip("|").split("|")
    total = sum(map(len, cells))
    return [len(cell) / total for cell in cells]


def test_first_passage_protocol_column_holds_its_longest_label() -> None:
    # Given Pandoc's separator-length rule for wide pipe tables.
    widths = _relative_widths(PASSAGE_TABLE_SEPARATOR)
    # Then the label column is widest and the six numeric columns share the rest.
    assert len(widths) == 7
    assert (
        PASSAGE_TABLE_SEPARATOR.startswith("|:-")
        and PASSAGE_TABLE_SEPARATOR.count("-:|") == 6
    )
    assert widths[0] > 0.18 > max(widths[1:])
    assert max(map(len, PASSAGE_PROTOCOLS)) == len("Uninformative cues")
