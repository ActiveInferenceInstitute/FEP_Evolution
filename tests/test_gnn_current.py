"""Current admitted GNN identity and model annotation contracts."""

import ast
import json
import os
from hashlib import sha256
from pathlib import Path

import pytest

from synthesis.gnn_audit import MODELS, REQUIRED_SECTIONS, missing_required_sections
from synthesis.source_admission import DEFAULT_MANIFEST, SourceReceipt, UpstreamError
from synthesis.upstream import gnn_source_version, inspect_gnn_model

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/evolution_agent.md"


@pytest.fixture
def current_gnn_root() -> Path:
    root = os.environ.get("GNN_ROOT")
    if root is None:
        pytest.fail("Current-version integration requires GNN_ROOT")
    return Path(root)


def version_source(tmp_path: Path, content: str) -> SourceReceipt:
    relative = "src/gnn/__init__.py"
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_text(content)
    return SourceReceipt(
        str(tmp_path), "0" * 40, ((relative, sha256(path.read_bytes()).hexdigest()),)
    )


def test_version_is_read_from_admitted_source_without_executing_it(tmp_path):
    marker = tmp_path / "should-not-exist"
    source = version_source(
        tmp_path,
        "__version__ = '1.2.3'\nraise RuntimeError('source must not execute')\n"
        + f"open({str(marker)!r}, 'w').write('wrong')\n",
    )
    assert gnn_source_version(source) == "1.2.3"
    assert not marker.exists()


@pytest.mark.parametrize(
    "content",
    [
        "VALUE = 1\n",
        "__version__ = 7\n",
        "__version__ = '1' + '.2.3'\n",
        "__version__ = ''\n",
        "__version__ = ' 1.2.3'\n",
        "__version__ = '1.2.3'\n__version__ = '1.2.4'\n",
    ],
)
def test_missing_nonliteral_or_ambiguous_source_versions_refuse(tmp_path, content):
    with pytest.raises(UpstreamError, match="one literal package version"):
        gnn_source_version(version_source(tmp_path, content))


@pytest.mark.integration
@pytest.mark.parametrize(
    "filename",
    ["evolution_agent.md", "evolution_environment.md", "synaptic_sequence.md"],
)
def test_authored_annotations_are_parsed_by_current_gnn(current_gnn_root, filename):
    path = ROOT / "models" / filename
    metadata = inspect_gnn_model(
        path, current_gnn_root, strict_validation=filename != "synaptic_sequence.md"
    )
    pin = json.loads(DEFAULT_MANIFEST.read_text())["gnn"]
    assert metadata.gnn_version == pin["version"]
    assert metadata.revision == pin["revision"]
    assert metadata.model_sha256 == sha256(path.read_bytes()).hexdigest()
    assert metadata.ontology_mapping["s"] == "HiddenState"
    assert metadata.ontology_mapping["o"] == "Observation"
    assert metadata.ontology_mapping["D"] == "Prior"
    assert ("s", ">", "o") in metadata.connections
    assert metadata.extraction_schema_version == "1.0.0"
    assert metadata.num_states > 0 and metadata.num_observations > 0
    assert metadata.gnn_section == (
        "FinitePhaseGaussianObservationHMM"
        if filename == "synaptic_sequence.md"
        else "ActInfPOMDP"
    )
    assert "obo:" not in metadata.model_dump_json()
    if filename == "synaptic_sequence.md":
        assert metadata.dimension_provenance["num_actions"].source == "default"
    else:
        assert (
            metadata.dimension_provenance["num_actions"].source
            == "inferred_from_B_shape"
        )


@pytest.mark.integration
@pytest.mark.parametrize("section", [None, "AlternateDiscreteSection"])
def test_section_metadata_preserves_the_actual_parsed_value(
    current_gnn_root, tmp_path, section
):
    replacement = "" if section is None else "## GNNSection\n" + section + "\n"
    path = tmp_path / "section-metadata.md"
    path.write_text(
        MODEL.read_text().replace("## GNNSection\nActInfPOMDP\n", replacement)
    )
    metadata = inspect_gnn_model(path, current_gnn_root)
    assert metadata.gnn_section == section


@pytest.mark.integration
def test_unknown_ontology_annotation_is_not_promoted_to_a_mapping(
    current_gnn_root, tmp_path
):
    path = tmp_path / "unknown.md"
    path.write_text(
        MODEL.read_text().replace("s=HiddenState", "s=UnregisteredOntologyLabel")
    )
    with pytest.raises(UpstreamError, match="Undeclared GNN ontology labels"):
        inspect_gnn_model(path, current_gnn_root)


@pytest.mark.integration
def test_misnamed_annotation_section_is_explicitly_unavailable(
    current_gnn_root, tmp_path
):
    path = tmp_path / "misnamed.md"
    path.write_text(
        MODEL.read_text().replace(
            "## ActInfOntologyAnnotation", "## OntologyAnnotation"
        )
    )
    with pytest.raises(UpstreamError, match="requires ActInfOntologyAnnotation"):
        inspect_gnn_model(path, current_gnn_root)


def test_every_authored_model_declares_every_required_gnn_section() -> None:
    for path in sorted(MODELS.glob("*.md")):
        assert missing_required_sections(path.read_text(encoding="utf-8")) == (), path
    assert missing_required_sections("## GNNSection\nx\n") == (
        "GNNVersionAndFlags",
        "ModelName",
        "ModelAnnotation",
        "StateSpaceBlock",
        "Connections",
        "InitialParameterization",
        "Time",
        "Footer",
    )
    with pytest.raises(TypeError):
        _ = missing_required_sections(b"## Footer")  # pyright: ignore[reportArgumentType]


def test_required_sections_match_the_pinned_gnn_contract(
    current_gnn_root: Path,
) -> None:
    tree = ast.parse(
        (current_gnn_root / "src/gnn/schemas/section_contract.py").read_text()
    )
    found: tuple[str, ...] | None = None
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "REQUIRED_SECTIONS"
            and node.value is not None
        ):
            found = tuple(str(x) for x in ast.literal_eval(node.value))
    assert found == REQUIRED_SECTIONS
