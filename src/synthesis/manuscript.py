import json
import re
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import ClassVar, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .number_format import is_verbatim, typeset
from .quantity_words import (
    glued_digits,
    number_form_glyph,
    prose_of,
    quantity_hits,
    registry_hits,
)

TOKEN: Final = re.compile(r"\{\{([a-z][a-zA-Z0-9_.]*)\}\}")
NUMBER: Final = re.compile(r"(?<![\w])\d+(?:\.\d+)?")
RAW_MATH: Final = re.compile(
    r"\\[A-Za-z]+|[\u0370-\u03ff\u2070-\u209f\u2200-\u22ff±×÷¹²³]"
)
GENERATED_MATH: Final = re.compile(
    r"(?<!\\)\$\$[\s\S]*?\$\$|(?<!\\)\$(?:\\.|[^$\\])*\$"
)
VISUAL_CALLOUT: Final = re.compile(r"\\autoref\{((?:fig|tbl):[a-z][a-z0-9_-]*)\}")
FRONT_CALLOUT: Final = re.compile(
    r"\\hyperlink\{(front:[a-z][a-z0-9_-]*)\}\{([^{}]+)\}"
)


class InjectionError(ValueError):
    detail: str

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class ManuscriptValue:
    key: str
    rendered: str
    source: str


@dataclass(frozen=True, slots=True)
class TokenUse:
    source: str
    line: int
    key: str
    origin: str


def audit_template(content: str, source: str) -> None:
    remaining = TOKEN.sub("", content)
    remaining = FRONT_CALLOUT.sub(r"\2", VISUAL_CALLOUT.sub("", remaining))
    remaining = re.sub(r"\[@[a-z][a-z0-9_-]*\]|\[\d+\](?![\[(])", "", remaining)
    if "{{" in remaining or "}}" in remaining:
        raise InjectionError(f"Malformed variable token in {source}")
    if (
        "$" in remaining
        or r"\(" in remaining
        or r"\[" in remaining
        or RAW_MATH.search(remaining)
    ):
        raise InjectionError(
            f"Handwritten mathematical variables in {source}; use the notation registry"
        )
    literal = NUMBER.search(remaining)
    if literal:
        raise InjectionError(
            f"Handwritten numeric value {literal.group()} in {source}; use a registry token"
        )
    glyph = number_form_glyph(remaining)
    if glyph is not None:
        raise InjectionError(
            f"Handwritten number-form character {glyph!r} in {source}; use a registry token"
        )
    attached = glued_digits(prose_of(remaining))
    if attached is not None:
        raise InjectionError(
            f"Handwritten numeric value {attached} in {source}; use a registry token"
        )
    spelled = quantity_hits(remaining)
    if spelled:
        name, text = spelled[0]
        raise InjectionError(
            f"Spelled quantity {text!r} ({name}) in {source}; use a registry token"
        )


@dataclass(frozen=True, slots=True)
class ManuscriptRegistry:
    values: tuple[ManuscriptValue, ...]

    def __post_init__(self) -> None:
        # Numbers are typeset once, here, so the manifest and every rendering show
        # the same text however the registry was assembled; the rewrite is stable.
        object.__setattr__(
            self,
            "values",
            tuple(
                value
                if is_verbatim(value.key)
                else ManuscriptValue(value.key, typeset(value.rendered), value.source)
                for value in self.values
            ),
        )
        keys = [value.key for value in self.values]
        if len(keys) != len(set(keys)):
            raise InjectionError("Duplicate manuscript variable")
        if any(
            not value.source or TOKEN.fullmatch("{{" + value.key + "}}") is None
            for value in self.values
        ):
            raise InjectionError("Invalid variable identity or missing provenance")
        spelled = registry_hits((value.key, value.rendered) for value in self.values)
        if spelled:
            key, name, text = spelled[0]
            raise InjectionError(
                f"Generated value {key} spells a quantity {text!r} ({name})"
            )

    def render(self, content: str, source: str) -> tuple[str, tuple[TokenUse, ...]]:
        audit_template(content, source)
        lookup = {value.key: value for value in self.values}
        uses: list[TokenUse] = []
        for match in TOKEN.finditer(content):
            key = match.group(1)
            if key not in lookup:
                raise InjectionError(f"Unknown manuscript variable {key} in {source}")
            uses.append(
                TokenUse(
                    source,
                    content.count("\n", 0, match.start()) + 1,
                    key,
                    lookup[key].source,
                )
            )
        rendered = TOKEN.sub(lambda match: lookup[match.group(1)].rendered, content)
        if TOKEN.search(GENERATED_MATH.sub("", rendered)):
            raise InjectionError("A registry value introduced an unresolved token")
        return rendered, tuple(uses)

    def write_manifest(
        self, output: Path, uses: tuple[TokenUse, ...], rendered: str
    ) -> None:
        manifest = {
            "schema_version": 1,
            "variables": [asdict(value) for value in self.values],
            "uses": [asdict(use) for use in uses],
            "variable_count": len(self.values),
            "token_count": len(uses),
            "rendered_sha256": sha256(rendered.encode()).hexdigest(),
            "rules": {
                "handwritten_numeric_values": False,
                "handwritten_math": False,
                "unknown_tokens": False,
            },
        }
        _ = output.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


class ManifestRules(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="forbid", frozen=True
    )
    handwritten_numeric_values: bool
    handwritten_math: bool
    unknown_tokens: bool


class ManuscriptManifest(BaseModel):
    """Strict on-disk injection ledger; registry origins are descriptive text."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="forbid", frozen=True
    )
    schema_version: int = Field(ge=1, le=1)
    variables: tuple[ManuscriptValue, ...]
    uses: tuple[TokenUse, ...]
    variable_count: int = Field(ge=0)
    token_count: int = Field(ge=0)
    rendered_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rules: ManifestRules


def load_manifest(path: Path) -> ManuscriptManifest:
    """Parse the manifest without accepting type coercion or unrecognized fields."""
    try:
        manifest = ManuscriptManifest.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise InjectionError(f"Invalid manuscript manifest: {error}") from error
    if (
        manifest.rules.handwritten_numeric_values
        or manifest.rules.handwritten_math
        or manifest.rules.unknown_tokens
    ):
        raise InjectionError(
            "Manifest must prohibit handwritten values, math, and unknown tokens"
        )
    if manifest.variable_count != len(
        manifest.variables
    ) or manifest.token_count != len(manifest.uses):
        raise InjectionError("Manifest counts do not match its variables and uses")
    _ = ManuscriptRegistry(manifest.variables)
    return manifest
