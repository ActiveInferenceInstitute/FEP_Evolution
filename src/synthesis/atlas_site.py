"""Offline HTML presentation of retained atlas figures and source evidence."""

import re
from dataclasses import dataclass
from html import escape
from typing import Final, override
from xml.etree import ElementTree

SVG_NAMESPACE: Final = "http://www.w3.org/2000/svg"
STEM: Final = re.compile(r"^[a-z][a-z0-9-]{0,100}$")
REPOSITORY: Final = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
REVISION: Final = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True, slots=True)
class AtlasRenderError(ValueError):
    """A generated plot or provenance link could not be rendered safely."""

    reason: str

    @override
    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class AtlasSource:
    """An exact inspected source identity, separate from proof acceptance."""

    label: str
    repository: str
    revision: str
    version: str | None = None


@dataclass(frozen=True, slots=True)
class AtlasFigure:
    """Generated SVG and the finite scientific interpretation of its arrays."""

    stem: str
    title: str
    caption: str
    hypotheses: tuple[str, ...]
    svg: str


@dataclass(frozen=True, slots=True)
class AtlasPage:
    """Escaped presentation metadata; no network or source loading happens here."""

    title: str
    generated_at: str
    scope: str
    model_path: str
    model_metadata: str
    execution_metadata: str
    software_observed_at: str
    software: tuple[tuple[str, str], ...]
    sources: tuple[AtlasSource, ...]
    checks: tuple[tuple[str, float], ...]
    formal_status: str


def _inline_svg(svg: str, prefix: str) -> str:
    """Embed a generated plot with local IDs and no executable/network content."""
    start = svg.find("<svg")
    if start < 0 or len(svg) > 8_388_608:
        raise AtlasRenderError("Expected a bounded generated SVG figure")
    fragment = svg[start:].strip()
    try:
        root = ElementTree.fromstring(fragment)
    except ElementTree.ParseError as error:
        raise AtlasRenderError("Malformed generated SVG figure") from error
    if root.tag != "{" + SVG_NAMESPACE + "}svg":
        raise AtlasRenderError("Expected an SVG root element")
    identifiers: set[str] = set()
    for element in root.iter():
        local = element.tag.rsplit("}", 1)[-1].casefold()
        if local in {"script", "foreignobject", "iframe", "audio", "video"}:
            raise AtlasRenderError("Executable SVG content is not a plot")
        for attribute, value in element.attrib.items():
            name = attribute.rsplit("}", 1)[-1].casefold()
            if name.startswith("on"):
                raise AtlasRenderError("SVG event handlers are not plot content")
            if name == "href" and not value.startswith(("#", "data:image/png;base64,")):
                raise AtlasRenderError("SVG plot contains a nonlocal resource")
            if name == "id":
                if value in identifiers:
                    raise AtlasRenderError("SVG plot contains duplicate identifiers")
                identifiers.add(value)
        if local == "style" and element.text:
            style = element.text.casefold().replace(" ", "")
            if any(
                token in style
                for token in ("@import", "url(http", "url(//", "javascript:")
            ):
                raise AtlasRenderError("SVG plot contains a nonlocal style")
    for identifier in sorted(identifiers, key=len, reverse=True):
        replacement = prefix + "-" + identifier
        fragment = fragment.replace(
            'id="' + identifier + '"', 'id="' + replacement + '"'
        )
        fragment = fragment.replace(
            'href="#' + identifier + '"', 'href="#' + replacement + '"'
        )
        fragment = fragment.replace(
            "url(#" + identifier + ")", "url(#" + replacement + ")"
        )
    return fragment


def render_atlas_site(page: AtlasPage, figures: tuple[AtlasFigure, ...]) -> str:
    """Return one self-contained SVG gallery with relative artifact downloads."""
    stems = [figure.stem for figure in figures]
    if (
        not figures
        or len(set(stems)) != len(stems)
        or any(STEM.fullmatch(stem) is None for stem in stems)
    ):
        raise AtlasRenderError("Atlas figures require unique bounded filename stems")
    panels: list[str] = []
    for figure in figures:
        assumptions = "".join(
            "<li>" + escape(item) + "</li>" for item in figure.hypotheses
        )
        downloads = " · ".join(
            f'<a href="figures/{figure.stem}.{suffix}" download>{suffix.upper()}</a>'
            for suffix in ("png", "svg", "pdf")
        )
        panels.append(
            f'<article id="{figure.stem}"><h2 id="{figure.stem}-title">{escape(figure.title)}</h2>'
            + f'<p class="caption">{escape(figure.caption)}</p>'
            + f'<div class="plot" role="img" aria-labelledby="{figure.stem}-title">{_inline_svg(figure.svg, figure.stem)}</div>'
            + f'<p class="downloads">Download this figure: {downloads}</p>'
            + f"<details><summary>Hypotheses and interpretation</summary><ul>{assumptions}</ul></details></article>"
        )
    sources: list[str] = []
    for source in page.sources:
        if (
            REPOSITORY.fullmatch(source.repository) is None
            or REVISION.fullmatch(source.revision) is None
        ):
            raise AtlasRenderError(
                "Atlas source links require an exact repository and revision"
            )
        version = "" if source.version is None else " · " + escape(source.version)
        url = f"https://github.com/{source.repository}/tree/{source.revision}"
        sources.append(
            f"<li><strong>{escape(source.label)}</strong>{version}<br>"
            + f'<a href="{url}">{escape(source.repository)}</a><br><code>{source.revision}</code></li>'
        )
    software = "".join(
        "<tr><td>"
        + escape(name)
        + "</td><td><code>"
        + escape(version)
        + "</code></td></tr>"
        for name, version in page.software
    )
    checks = "".join(
        f"<tr><td>{escape(name.replace('_', ' '))}</td><td><code>{value:.6g}</code></td></tr>"
        for name, value in page.checks
    )
    navigation = " · ".join(
        f'<a href="#{figure.stem}">{escape(figure.title)}</a>' for figure in figures
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; base-uri 'none'; form-action 'none'">
<title>{escape(page.title)}</title>
<style>
:root{{color-scheme:light;font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#1b2938;background:#eef2f5;line-height:1.55}}
*{{box-sizing:border-box}}body{{margin:0}}header{{background:#13283a;color:white;padding:2.8rem max(1.3rem,calc((100vw - 1120px)/2)) 2rem}}header p{{max-width:80ch;color:#dce6ee}}h1{{font-size:clamp(1.7rem,4vw,2.6rem);line-height:1.15;margin:0 0 1rem}}h2{{line-height:1.25;font-size:1.4rem}}h3{{font-size:1.05rem}}a{{color:#075c91;text-underline-offset:.15em}}header a{{color:#c3e5ff}}main{{max-width:1160px;margin:auto;padding:1.3rem}}article,section{{background:white;padding:1.5rem;margin:0 0 1.3rem;border-radius:.65rem;box-shadow:0 2px 9px #13283a0d}}.caption{{max-width:95ch}}.plot svg{{width:100%;height:auto;display:block}}.downloads{{font-size:.9rem}}details{{border-top:1px solid #dce3e8;padding-top:.8rem}}summary{{cursor:pointer;font-weight:650}}code,pre{{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:.85em}}code{{overflow-wrap:anywhere}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f5f7;padding:1rem;border-radius:.4rem}}.columns{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1.4rem}}.sources{{list-style:none;padding:0}}.sources li{{margin-bottom:1rem}}table{{border-collapse:collapse;width:100%;font-size:.9rem}}th,td{{padding:.5rem;text-align:left;border-bottom:1px solid #e3e9ed}}th{{color:#385166}}.muted{{color:#516373;font-size:.9rem}}.scope{{background:#eaf3f8;border-left:4px solid #1273a3;padding:.8rem 1rem}}nav{{font-size:.9rem}}footer{{max-width:1120px;margin:0 auto;padding:0 1.3rem 2rem;color:#516373;font-size:.85rem}}@media(max-width:600px){{main{{padding:.7rem}}article,section{{padding:1rem}}}}@media print{{body{{background:white}}header{{color:#1b2938;background:white;padding:1rem}}header p,header a{{color:#1b2938}}article,section{{box-shadow:none;border:1px solid #ddd;break-inside:avoid}}details{{display:block}}}}
</style></head><body>
<header><h1>{escape(page.title)}</h1><p>{escape(page.scope)}</p><p>Built {escape(page.generated_at)}. Current software selection was observed {escape(page.software_observed_at)}.</p><nav aria-label="Figure navigation">{navigation}</nav></header>
<main><section><h2>Read the model and retain the evidence</h2><p class="scope">These are finite synthetic witnesses. Information is in nats; replicator time and fitness scores are dimensionless. The figures contain no measured biological effect or physical thermodynamic free energy.</p><p>The controller is authored in <code>{escape(page.model_path)}</code> and parsed and executed through the pinned GNN source. Raw preference utilities and outcome preferences do not define offspring production.</p><p><a href="atlas-arrays.npz" download>Retained arrays (NPZ)</a> · <a href="summary.json">Source-bound summary (JSON)</a></p></section>
{"".join(panels)}
<section><h2>Provenance and scope</h2><div class="columns"><div><h3>Four upstream sources</h3><ul class="sources">{"".join(sources)}</ul></div><div><h3>Actual runtime versions</h3><table><thead><tr><th>Component</th><th>Verified version</th></tr></thead><tbody>{software}</tbody></table><p class="muted">Offline verification checks the selected releases against the running environment. It does not query a moving registry during this build.</p></div></div><p>{escape(page.formal_status)}</p><details><summary>Identity and integration residuals</summary><table><thead><tr><th>Check</th><th>Observed error</th></tr></thead><tbody>{checks}</tbody></table></details><details><summary>Actual GNN model extraction</summary><pre>{escape(page.model_metadata)}</pre></details><details><summary>Native operation counts</summary><pre>{escape(page.execution_metadata)}</pre></details></section></main>
<footer>All SVG figures are embedded in this page. Downloads remain local files beside it. Source links lead to exact upstream revisions; they do not turn a finite model into empirical evidence.</footer></body></html>"""
