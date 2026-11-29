"""Hydrate the scientific registry and render through the admitted template API."""

import json
import os
from dataclasses import asdict
from pathlib import Path

from .bibliography import render_bibtex, validate_bibliography
from .compiled_equations import compiled_document_body
from .domain_structure import validate_domain_outline
from .frontmatter import validate_graphical_abstract_pages
from .manuscript import ManuscriptRegistry, TokenUse
from .manuscript_structure import manuscript_sources
from .metadata_abstract import check_metadata
from .publication import (
    CoverAssets,
    load_publication,
    validate_cover_pdf_text,
    validate_equation_anchors,
    validate_equation_labels,
    validate_publication_cover,
)
from .scholarship import render_citations, validate_citations
from .source_lineage import ROOT
from .template_rendering import render_with_template
from .visual_references import (
    validate_rendered_contents,
    validate_rendered_visual_references,
    validate_visual_references,
)


def render_manuscript(output: Path, registry: ManuscriptRegistry) -> None:
    """Build from current markdown and numerical tables; retain compiler output."""
    _ = validate_domain_outline(ROOT)
    templates = manuscript_sources(ROOT)
    citation_keys = validate_citations(
        "\n\n".join(p.read_text() for p in templates), require_all=True
    )
    rendered: list[str] = []
    uses: list[TokenUse] = []
    for path in templates:
        text, tokens = registry.render(
            render_citations(path.read_text()), str(path.relative_to(ROOT))
        )
        rendered.append(text)
        uses.extend(tokens)
    content = "\n\n".join(rendered)
    validate_equation_labels(content)
    visuals = validate_visual_references(content)
    check_metadata(ROOT, content)
    publication = load_publication(ROOT)
    registry.write_manifest(output / "manuscript-variables.json", tuple(uses), content)
    manuscript = output / "manuscript.md"
    _ = manuscript.write_text(content)
    _ = (output / "references.bib").write_text(render_bibtex())
    body = "\n\n".join(
        section
        for path, section in zip(templates, rendered, strict=True)
        if path.name != "01_00_cover.md"
    )
    template_root = Path(os.environ["FEP_TEMPLATE_ROOT"]).resolve()
    template = render_with_template(output, body, publication, template_root)
    _ = (output / "template-rendering.json").write_text(
        json.dumps(asdict(template), indent=2) + "\n"
    )
    if (output / "manuscript.pdf").stat().st_size < 1000:
        raise RuntimeError("Rendered manuscript is empty")
    _ = validate_graphical_abstract_pages(output / "manuscript.pdf")
    native_tex = (output / "manuscript.tex").read_text()
    native_body = compiled_document_body(native_tex)
    validate_equation_labels(native_body)
    validate_publication_cover(
        publication,
        native_tex,
        CoverAssets(
            tex_directory=output / "template-project/output/pdf",
            graphical_abstract=output
            / "template-project/output/figures/graphical_abstract.pdf",
        ),
    )
    validate_cover_pdf_text(publication, output / "manuscript.pdf")
    auxiliary = (output / "manuscript.aux").read_text()
    validate_equation_anchors(content, auxiliary)
    validate_rendered_visual_references(
        visuals, native_body, auxiliary, output / "manuscript.pdf"
    )
    validate_rendered_contents(
        (output / "manuscript.toc").read_text(), output / "manuscript.pdf"
    )
    validate_bibliography(auxiliary, citation_keys)
    log = (output / "manuscript.log").read_text()
    if "There were undefined" in log or "multiply defined" in log:
        raise RuntimeError("Manuscript has unresolved or duplicate references")
    if r"Overfull \vbox" in log:
        raise RuntimeError("Manuscript has overflowing vertical boxes")
