import re
from pathlib import Path

from .scholarship import DEFAULT_REFERENCES, ScholarshipError, load_references


def _tex(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def _bibtex_author(author: str) -> str:
    """Preserve declared group authors and encode personal suffixes for BibTeX."""
    if author in {
        "Active Inference Institute",
        "SciPy 1.0 Contributors",
        "National Institute of Standards and Technology",
    }:
        return "{" + _tex(author) + "}"
    words = author.split()
    if (
        "," in author
        or len(words) < 3
        or words[-1] not in {"Jr.", "Jr", "Sr.", "Sr", "II", "III", "IV"}
    ):
        return _tex(author)
    family_start = len(words) - 2
    while family_start > 0 and words[family_start - 1][0].islower():
        family_start -= 1
    family = " ".join(words[family_start:-1])
    given = " ".join(words[:family_start])
    return _tex(family) + ", " + _tex(words[-1]) + ", " + _tex(given)


def render_bibtex(path: Path | str = DEFAULT_REFERENCES) -> str:
    entries: list[str] = []
    for reference in load_references(path):
        fields = {
            "author": " and ".join(
                _bibtex_author(author) for author in reference.authors
            ),
            "year": str(reference.year),
            "title": "{" + _tex(reference.title) + "}",
        }
        kind = (
            "misc" if reference.venue.startswith(("Software", "arXiv")) else "article"
        )
        if reference.doi is not None:
            fields["doi"] = _tex(reference.doi)
        if kind == "misc" or reference.doi is None:
            fields["url"] = _tex(
                "https://doi.org/" + reference.doi
                if reference.doi is not None
                else reference.verification_url
            )
        fields["howpublished" if kind == "misc" else "journal"] = _tex(reference.venue)
        locator = re.fullmatch(r"(\d+)(?:\(([^)]+)\))?(?:, (.+))?", reference.locator)
        if kind == "article" and locator:
            fields["volume"] = locator.group(1)
            if locator.group(2):
                fields["number"] = _tex(locator.group(2))
            if locator.group(3):
                fields["pages"] = _tex(locator.group(3)).replace("-", "--")
        else:
            fields["note"] = _tex(reference.locator)
        entries.append(
            "@"
            + kind
            + "{"
            + reference.key
            + ",\n"
            + ",\n".join(
                "  " + key + " = {" + value + "}" for key, value in fields.items()
            )
            + "\n}"
        )
    return "\n\n".join(entries) + "\n"


def validate_bibliography(auxiliary: str, keys: tuple[str, ...]) -> None:
    cited = {
        key
        for match in re.finditer(r"\\citation\{([^}]+)\}", auxiliary)
        for key in match.group(1).split(",")
    }
    resolved = [
        match.group(1) for match in re.finditer(r"\\bibcite\{([^}]+)\}", auxiliary)
    ]
    if cited != set(keys) or set(resolved) != cited or len(resolved) != len(cited):
        raise ScholarshipError(
            "Native citations and compiled bibliography do not match"
        )
