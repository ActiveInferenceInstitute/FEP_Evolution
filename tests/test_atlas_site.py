"""Offline gallery behavior using a real retained Matplotlib SVG resource."""

import json
import re
from dataclasses import replace
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

import pytest

from synthesis.atlas_site import (
    AtlasFigure,
    AtlasPage,
    AtlasRenderError,
    AtlasSource,
    render_atlas_site,
)

FIXTURES = Path(__file__).parent / "fixtures" / "atlas"


class GalleryDocument(HTMLParser):
    """Inspect rendered HTML as a reader would, without running any browser code."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags = []
        self.links = []
        self.identifiers = []
        self.text = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        attributes = dict(attrs)
        if tag == "a":
            self.links.append(attributes.get("href"))
        if "id" in attributes:
            self.identifiers.append(attributes["id"])

    def handle_data(self, data):
        self.text.append(data)


@pytest.fixture
def retained_svg():
    path = FIXTURES / "retained-matplotlib.svg"
    raw = path.read_bytes()
    provenance = json.loads((FIXTURES / "retained-matplotlib.json").read_text())
    assert sha256(raw).hexdigest() == provenance["retained_artifact_sha256"]
    return raw.decode()


@pytest.fixture
def page():
    return AtlasPage(
        title="Finite information atlas",
        generated_at="2026-11-05T17:00:00+00:00",
        scope="A synthetic witness with no empirical biological calibration.",
        model_path="models/evolution_environment.md",
        model_metadata='{"states": 3}',
        execution_metadata='{"posterior_calls": 3}',
        software_observed_at="2026-11-05T16:00:00+00:00",
        software=(("numpy", "2.5.4"),),
        sources=(
            AtlasSource(
                "GNN",
                "ActiveInferenceInstitute/Generalized_Notation_Notation",
                "e736fef769853da2ba23cfe7137978da01f25cfd",
                "5.0.3",
            ),
        ),
        checks=(("selection_identity_error", 1e-15),),
        formal_status="Source admission is separate from theorem acceptance.",
    )


@pytest.fixture
def figure(retained_svg):
    return AtlasFigure(
        stem="selection-witness",
        title="Selection witness",
        caption="Finite probability laws with explicitly supplied weights.",
        hypotheses=("One shared reference law.", "Information is in nats."),
        svg=retained_svg,
    )


def test_real_plot_can_be_embedded_twice_with_independent_ids_and_local_downloads(
    page, figure
):
    second = replace(figure, stem="transmission-witness", title="Transmission witness")
    html = render_atlas_site(page, (figure, second))
    document = GalleryDocument()
    document.feed(html)
    assert document.tags.count("svg") == 2
    assert len(document.identifiers) == len(set(document.identifiers))
    assert "img" not in document.tags
    for stem in (figure.stem, second.stem):
        assert "#" + stem in document.links
        assert {f"figures/{stem}.{suffix}" for suffix in ("png", "svg", "pdf")} <= set(
            document.links
        )
    assert {"atlas-arrays.npz", "summary.json"} <= set(document.links)
    fragments = re.findall(r"<svg\b.*?</svg>", html, flags=re.DOTALL)
    assert len(fragments) == 2
    identifier_sets = []
    for fragment in fragments:
        root = ElementTree.fromstring(fragment)
        identifiers = {
            element.attrib["id"] for element in root.iter() if "id" in element.attrib
        }
        assert identifiers
        identifier_sets.append(identifiers)
        references = re.findall(r"url\(#([^)]*)\)", fragment)
        assert references and set(references) <= identifiers
    assert identifier_sets[0].isdisjoint(identifier_sets[1])


def test_metadata_displays_as_literal_text_and_source_link_is_exact(page, figure):
    literal = '<script>alert("metadata")</script> & <next>'
    source = replace(page.sources[0], label=literal, version=literal)
    page = replace(
        page,
        title=literal,
        scope=literal,
        model_path=literal,
        model_metadata=literal,
        execution_metadata=literal,
        software=((literal, literal),),
        sources=(source,),
        formal_status=literal,
    )
    figure = replace(figure, title=literal, caption=literal, hypotheses=(literal,))
    document = GalleryDocument()
    document.feed(render_atlas_site(page, (figure,)))
    assert literal in "".join(document.text)
    assert "script" not in document.tags and "next" not in document.tags
    assert (
        "https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/"
        "tree/e736fef769853da2ba23cfe7137978da01f25cfd"
    ) in document.links


@pytest.mark.parametrize(
    "injected",
    [
        '<script>alert("plot")</script>',
        "<foreignObject><div>not a retained plot</div></foreignObject>",
        '<g onload="alert(1)"/>',
        '<image href="https://example.org/external.png"/>',
        '<image href="//example.org/external.png"/>',
        "<style>@import url(https://example.org/external.css);</style>",
        '<g id="figure_1"/>',
    ],
)
def test_nonlocal_or_executable_replacements_are_refused(page, figure, injected):
    changed = figure.svg.replace("</svg>", injected + "</svg>")
    with pytest.raises(AtlasRenderError):
        render_atlas_site(page, (replace(figure, svg=changed),))


@pytest.mark.parametrize("svg", ["not an SVG", "<svg>", '<svg xmlns="urn:other"/>'])
def test_unreadable_svg_does_not_produce_a_partial_gallery(page, figure, svg):
    with pytest.raises(AtlasRenderError):
        render_atlas_site(page, (replace(figure, svg=svg),))


def test_absent_duplicate_or_path_like_figure_names_cannot_become_downloads(
    page, figure
):
    for figures in ((), (figure, figure), (replace(figure, stem="../escape"),)):
        with pytest.raises(AtlasRenderError):
            render_atlas_site(page, figures)


@pytest.mark.parametrize(
    "source",
    [
        AtlasSource("GNN", "https://github.com/owner/repo", "a" * 40),
        AtlasSource("GNN", "owner/repo", "moving-main"),
    ],
)
def test_source_navigation_requires_a_repository_and_exact_revision(
    page, figure, source
):
    with pytest.raises(AtlasRenderError):
        render_atlas_site(replace(page, sources=(source,)), (figure,))
