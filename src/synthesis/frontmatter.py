"""Full-page concordance abstracts with verified physical PDF destinations."""

from pathlib import Path
from typing import Final

from pypdf import PdfReader

CONCORDANCE_PAGES: Final = (
    ("concordance-populations", "front:populations"),
    ("concordance-inference", "front:inference"),
    ("concordance-systems", "front:systems"),
)

CONCORDANCE_CAPTIONS: Final = (
    (
        "Population change and inheritance. Squares mark realized ancestry and phenotype, "
        "circles the reference laws and triangles the conditional laws or inheritance "
        "model. The fixation example compares conditions on the same count."
    ),
    (
        "Inference, growth and learning. Squares mark inputs and observations, "
        "circles the reference laws and checks, and triangles the model operations "
        "and posteriors. Each card ends with its finding."
    ),
    (
        "Scale, ecology and probability. Squares mark demographic events, records "
        "and measurement order. Circles mark retained states and reference laws. "
        "Triangles mark candidate reductions and model embeddings."
    ),
)


class FrontmatterError(ValueError):
    """The requested three-page concordance is missing or physically misplaced."""


def graphical_abstract_block() -> str:
    """Keep each vector abstract on its own page immediately after the cover."""
    pages: list[str] = []
    for (stem, anchor), caption in zip(
        CONCORDANCE_PAGES, CONCORDANCE_CAPTIONS, strict=True
    ):
        pages.append(
            "\\clearpage\n\\thispagestyle{empty}\n"
            + "\\hypertarget{"
            + anchor
            + "}{}\n"
            + "\\begingroup\n\\centering\n"
            + "\\includegraphics[width=\\textwidth,height=0.90\\textheight,keepaspectratio]"
            + "{figures/"
            + stem
            + ".pdf}\\par\n\\smallskip\n"
            + "{\\small\\raggedright "
            + caption
            + "\\par}\n\\endgroup\n\\clearpage"
        )
    return "```{=latex}\n" + "\n".join(pages) + "\n```"


def validate_graphical_abstract_pages(pdf: Path) -> tuple[int, ...]:
    """Read actual destinations: abstracts must occupy physical pages 2, 3, 4.

    Printed page numbers and source order alone cannot establish physical
    placement. Hyperref destinations are resolved against the actual page tree.
    """
    reader = PdfReader(pdf, strict=True)
    if len(reader.pages) < 5:
        raise FrontmatterError("Cover, three graphical abstracts and body are required")
    destinations = reader.named_destinations
    expected = {anchor for _, anchor in CONCORDANCE_PAGES}
    observed = {name for name in destinations if name.startswith("front:")}
    if observed != expected:
        raise FrontmatterError(
            "Graphical abstract destinations are missing or unexpected"
        )
    indices: list[int] = []
    for _, anchor in CONCORDANCE_PAGES:
        index = reader.get_destination_page_number(destinations[anchor])
        if index is None:
            raise FrontmatterError(
                "Graphical abstract destination has no physical page"
            )
        indices.append(index + 1)
    if indices != [2, 3, 4]:
        raise FrontmatterError(
            "Graphical abstracts must occupy physical pages 2, 3 and 4"
        )
    return tuple(indices)
