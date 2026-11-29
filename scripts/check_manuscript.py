"""Read-only reconstruction of manuscript injection and citation provenance."""

import os
import sys
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import Final

from src.synthesis.domain_structure import DomainStructureError, validate_domain_outline
from src.synthesis.manuscript import (
    InjectionError,
    ManuscriptRegistry,
    TokenUse,
    load_manifest,
)
from src.synthesis.manuscript_structure import manuscript_sources
from src.synthesis.metadata_abstract import (
    TEMPLATE,
    MetadataAbstractError,
    check_metadata,
)
from src.synthesis.publication import PublicationError
from src.synthesis.scholarship import ScholarshipError, render_citations
from src.synthesis.visual_references import validate_visual_references

ROOT: Final = Path(__file__).resolve().parents[1]


def check_manuscript(output: Path, *, root: Path = ROOT) -> None:
    """Require exact template reconstruction, digest, and ordered substitution uses.

    This validates injection consistency. The separate source receipt validates
    freshness of the simulation values and their scientific provenance.
    """
    source_root = root.resolve()
    if (source_root / "config/concordance_domains.json").exists():
        _ = validate_domain_outline(source_root)
    manifest = load_manifest(output / "manuscript-variables.json")
    registry = ManuscriptRegistry(manifest.variables)
    sections = manuscript_sources(source_root)
    if not sections:
        raise InjectionError("No manuscript templates found")
    rendered_sections: list[str] = []
    uses: list[TokenUse] = []
    for path in sections:
        if not path.resolve().is_relative_to(source_root):
            raise InjectionError("Manuscript template escapes source root")
        cited = render_citations(
            path.read_text(encoding="utf-8"), source_root / "config/references.json"
        )
        text, section_uses = registry.render(
            cited, path.relative_to(source_root).as_posix()
        )
        rendered_sections.append(text)
        uses.extend(section_uses)
    reconstructed = "\n\n".join(rendered_sections)
    _ = validate_visual_references(reconstructed)
    # A tree that has the abstract template must carry that abstract in its
    # citation and archive metadata; a tree without one has no abstract to carry.
    if (source_root / TEMPLATE).exists():
        check_metadata(source_root, reconstructed)
    encoded = reconstructed.encode("utf-8")
    if tuple(uses) != manifest.uses:
        raise InjectionError("Manifest token uses differ from current templates")
    if sha256(encoded).hexdigest() != manifest.rendered_sha256:
        raise InjectionError(
            "Manifest rendered digest differs from reconstructed manuscript"
        )
    if (output / "manuscript.md").read_bytes() != encoded:
        raise InjectionError(
            "Rendered manuscript differs from current templates and values"
        )


def main(arguments: Sequence[str]) -> int:
    try:
        if not arguments:
            output, root = (
                Path(os.environ.get("FEP_OUTPUT_DIR", str(ROOT / "output/revision"))),
                ROOT,
            )
        elif len(arguments) == 1:
            output, root = Path(arguments[0]), ROOT
        elif len(arguments) == 3 and arguments[1] == "--root":
            output, root = Path(arguments[0]), Path(arguments[2])
        else:
            raise InjectionError(
                "Usage: python -m scripts.check_manuscript [OUTPUT] [--root ROOT]"
            )
        check_manuscript(output, root=root)
    except (
        DomainStructureError,
        InjectionError,
        MetadataAbstractError,
        PublicationError,
        ScholarshipError,
        OSError,
    ) as error:
        print(f"Manuscript check failed: {error}", file=sys.stderr)
        return 1
    print(
        "Manuscript matches current templates, registry values, token uses, and visual callouts"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
