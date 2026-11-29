"""Read the Gaussian adapter's declared structural values from admitted GNN code."""

from pathlib import Path
from typing import Protocol, runtime_checkable

from .source_admission import UpstreamError, verify_source
from .synaptic_config import SynapticLayout, Value
from .upstream import extractor_module


class ParsedLayout(Protocol):
    initial_parameterization: dict[str, Value]


@runtime_checkable
class LayoutExtractor(Protocol):
    def extract_pomdp_from_file(
        self,
        path: Path,
        *,
        strict_validation: bool,
        on_error: str,
        insert_default_c: bool,
    ) -> ParsedLayout | None: ...


def read_gaussian_layout(path: Path, root: Path) -> SynapticLayout:
    """The continuous model never receives default categorical A/B/C/action tables."""
    source = verify_source(root, "gnn")
    with extractor_module(source) as extractor:
        if not isinstance(extractor, LayoutExtractor):
            raise UpstreamError("GNN Gaussian layout extractor is unavailable")
        parsed = extractor.extract_pomdp_from_file(
            path, strict_validation=False, on_error="raise", insert_default_c=False
        )
        if parsed is None:
            raise UpstreamError("GNN Gaussian layout did not parse")
        return SynapticLayout.model_validate(parsed.initial_parameterization)
