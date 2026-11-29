"""Check automatic equation numbering after the native template postprocessing."""

import re

from .publication import PublicationError, validate_equation_labels


def _active_tex(content: str) -> str:
    """Remove TeX comments, preserving escaped percent characters and newlines."""
    return re.sub(r"(?m)(^|[^\\])((?:\\\\)*)%[^\n]*", r"\1\2", content)


def _compiled_active_tex(content: str) -> str:
    """Mask comments and native literal code without interpreting TeX macros."""
    literal_environment = re.compile(
        r"\\begin\s*\{\s*(verbatim\*?|Verbatim\*?|BVerbatim|LVerbatim|lstlisting|minted|Highlighting|comment)\s*\}"
    )
    literal_command = re.compile(
        r"\\(?:verb\*?|Verb|lstinline)(?![A-Za-z@])(?:\[[^\]\n]*\])?([^A-Za-z0-9\s])"
    )
    command = re.compile(r"\\(?:[A-Za-z@]+|.)", re.DOTALL)
    fragments: list[str] = []
    index = 0
    while index < len(content):
        if content[index] == "%":
            end = content.find("\n", index)
            index = len(content) if end < 0 else end
            continue
        if content[index] == "\\":
            document_end = re.match(r"\\end\s*\{\s*document\s*\}", content[index:])
            if document_end is not None:
                fragments.append(document_end[0])
                return "".join(fragments)
            environment = literal_environment.match(content, index)
            if environment is not None:
                end = re.compile(
                    r"\\end\s*\{\s*" + re.escape(environment[1]) + r"\s*\}"
                ).search(content, environment.end())
                if end is None:
                    raise PublicationError("Unterminated native literal environment")
                fragments.append(" ")
                index = end.end()
                continue
            literal = literal_command.match(content, index)
            if literal is not None:
                end = content.find(literal[1], literal.end())
                if end < 0 or "\n" in content[literal.end() : end]:
                    raise PublicationError("Unterminated native inline literal")
                fragments.append(" ")
                index = end + 1
                continue
            control = command.match(content, index)
            if control is not None:
                fragments.append(control[0])
                index = control.end()
                continue
        fragments.append(content[index])
        index += 1
    return "".join(fragments)


def compiled_document_body(rendered_tex: str) -> str:
    """Return active document TeX after template postprocessing."""
    offset = 0
    body_start: int | None = None
    for line in rendered_tex.splitlines(keepends=True):
        marker = re.search(r"\\begin\s*\{\s*document\s*\}", _active_tex(line))
        if marker is not None:
            body_start = offset + marker.end()
            break
        offset += len(line)
    if body_start is None:
        raise PublicationError("Native TeX must contain one complete document body")
    active = r"\begin{document}" + _compiled_active_tex(rendered_tex[body_start:])
    beginnings = list(re.finditer(r"\\begin\s*\{\s*document\s*\}", active))
    endings = list(re.finditer(r"\\end\s*\{\s*document\s*\}", active))
    if (
        len(beginnings) != 1
        or len(endings) != 1
        or beginnings[0].end() > endings[0].start()
    ):
        raise PublicationError("Native TeX must contain one complete document body")
    return active[beginnings[0].end() : endings[0].start()]


def validate_compiled_displays(rendered_tex: str) -> None:
    """Apply automatic-numbering admission to actual postprocessed document TeX."""
    validate_equation_labels(compiled_document_body(rendered_tex))
