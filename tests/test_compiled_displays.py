"""Native postprocessing must not manufacture unnumbered mathematical displays."""

import pytest

from synthesis.compiled_equations import validate_compiled_displays
from synthesis.publication import PublicationError

NUMBERED = r"\begin{equation}\label{eq:law}\begin{aligned}a&=b\\c&=d\end{aligned}\end{equation}"


def test_actual_numbered_document_body_is_admitted() -> None:
    validate_compiled_displays(
        r"\documentclass{article}\begin{document}"
        + NUMBERED
        + r"Equation \eqref{eq:law}.\end{document}"
    )


@pytest.mark.parametrize(
    "display",
    [
        r"\[+0.07851, +0.10123\]",
        r"\[``adaptive'', ``fixed_contacts''\]",
        "$$a=b$$",
        r"\begin{equation*}a=b\end{equation*}",
        r"\begin{align*}a&=b\end{align*}",
        r"\begin{gather*}a=b\end{gather*}",
        r"\begin{displaymath}a=b\end{displaymath}",
    ],
)
def test_native_unnumbered_display_cannot_hide_behind_valid_numbered_equations(
    display: str,
) -> None:
    native = r"\begin{document}" + NUMBERED + "\n" + display + r"\end{document}"
    with pytest.raises(PublicationError, match="automatic numbered"):
        validate_compiled_displays(native)


def test_preamble_comments_and_native_code_literals_are_not_displays() -> None:
    native = (
        "% Not a body marker: \\begin{document}\n"
        + r"\newcommand{\displaymacro}[1]{\[#1\]}"
        + r"\newcommand{\VERB}{\Verb[commandchars=\\\{\}]}"
        + r"\begin{document}"
        + "\n% Literal comment: \\[ignored\\] $$ignored$$\n"
        + r"\verb|\[not math\]| \Verb!$$also literal$$! "
        + "\n\\begin{Verbatim}\n"
        + r"\begin{align*}code only\end{align*} \[literal\] % $$literal$$"
        + "\n\\end{Verbatim}\n"
        + NUMBERED
        + r"\end{document}"
    )
    validate_compiled_displays(native)


def test_escaped_percent_does_not_hide_a_later_actual_display() -> None:
    with pytest.raises(PublicationError, match="automatic numbered"):
        validate_compiled_displays(
            r"\begin{document}5\% then \[actual math\]\end{document}"
        )


@pytest.mark.parametrize(
    "body", [r"\verb|unterminated", r"\begin{verbatim}unterminated"]
)
def test_unclosed_literal_cannot_suppress_body_inspection(body: str) -> None:
    with pytest.raises(PublicationError, match="Unterminated native"):
        validate_compiled_displays(r"\begin{document}" + body + r"\end{document}")
