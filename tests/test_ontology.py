"""Concordance failures must remain unavailable, never inferred matches."""

import json
import subprocess
from hashlib import sha256
from pathlib import Path

import pytest

from synthesis.notation import symbols
from synthesis.notation_crosswalk import render_notation_crosswalk
from synthesis.ontology import (
    DEFAULT_CONCORDANCE,
    MAX_REGISTRY_BYTES,
    MAX_SOURCE_BYTES,
    ConcordanceError,
    load_concordance,
    render_concordance,
    source_url,
    verify_concordance_sources,
)


@pytest.fixture
def registry(tmp_path):
    document = json.loads(DEFAULT_CONCORDANCE.read_text())
    document["mappings"] = document["mappings"][:1]
    document["sources"]["cognitive"]["files"] = {
        document["mappings"][0]["cognitive"]["path"]: "a" * 64
    }
    path = tmp_path / "concordance.json"
    path.write_text(json.dumps(document))
    return path


def change_registry(path, mutate):
    document = json.loads(path.read_text())
    mutate(document)
    path.write_text(json.dumps(document))


@pytest.fixture
def source_fixture(registry, tmp_path, monkeypatch):
    document = json.loads(registry.read_text())
    concept = document["mappings"][0]
    roots = {key: tmp_path / key for key in document["sources"]}
    ontology = {
        "schema": "active-inference-ontology/source/v2",
        "terms": [
            {
                "id": concept["ontology"]["term_id"],
                "term": concept["ontology"]["label"],
                "definitions": {"primary": "A test definition."},
            }
        ],
    }
    contents = {
        "active_inference_ontology": json.dumps(ontology).encode(),
        "cognitive": ("# " + concept["cognitive"]["heading"] + "\n").encode(),
    }
    files = {}
    for key, root in roots.items():
        relative = next(iter(document["sources"][key]["files"]))
        target = root / relative
        target.parent.mkdir(parents=True)
        target.write_bytes(contents[key])
        document["sources"][key]["files"] = {
            relative: sha256(contents[key]).hexdigest()
        }
        files[key] = target
    registry.write_text(json.dumps(document))
    calls = []

    def git_run(command, **kwargs):
        calls.append((command, kwargs))
        key = Path(command[2]).name
        return subprocess.CompletedProcess(
            command, 0, document["sources"][key]["revision"] + "\n", ""
        )

    monkeypatch.setattr("synthesis.ontology.subprocess.run", git_run)
    return registry, roots, files, calls


def test_production_concordance_uses_real_opaque_ids_and_explicit_boundaries():
    concordance = load_concordance()
    assert len(concordance.mappings) == 32
    assert {
        mapping.ontology.term_id
        for mapping in concordance.mappings
        if mapping.id in {"coarse_graining", "niche_construction"}
        and mapping.ontology.qualification == "definition_present"
        and mapping.ontology.relation == "related"
    } == {"term-coarse-graining", "term-niche-construction"}
    assert {source.repository for source in concordance.sources.values()} == {
        "ActiveInferenceInstitute/cognitive",
        "ActiveInferenceInstitute/Active_Inference_Ontology",
    }
    assert all(mapping.boundary for mapping in concordance.mappings)
    assert all(
        mapping.ontology.qualification == "definition_present"
        for mapping in concordance.mappings
    )
    project = DEFAULT_CONCORDANCE.parent.parent
    assert all(
        (project / path).is_file()
        for mapping in concordance.mappings
        for path in mapping.local_paths
    )


def test_citations_are_pinned_and_rendering_does_not_claim_verification(registry):
    concordance = load_concordance(registry)
    source = concordance.sources["active_inference_ontology"]
    assert f"/blob/{source.revision}/ontology.source.json" in source_url(
        source, "ontology.source.json"
    )
    with pytest.raises(ConcordanceError, match="not pinned"):
        source_url(source, "unbound.md")
    text = render_concordance(concordance)
    assert "Registry-only rendering" in text
    assert "term-generative-model" in text
    assert "close; definition_present" in text


def test_reader_crosswalk_binds_symbols_and_pinned_targets():
    concordance = load_concordance()
    text = render_notation_crosswalk(concordance)
    catalog = {symbol.key: symbol.tex for symbol in symbols()}
    mappings = {mapping.id: mapping for mapping in concordance.mappings}
    for key in (
        "C",
        "aggregation",
        "rg_hidden_kl",
        "eco_resource",
        "eco_resource_kernel",
    ):
        assert f"${catalog[key]}$" in text
    source = concordance.sources["active_inference_ontology"]
    cognitive = concordance.sources["cognitive"]
    for identifier in (
        "likelihood",
        "posterior",
        "additive_trait_covariance",
        "coarse_graining",
    ):
        mapping = mappings[identifier]
        term, page = mapping.ontology, mapping.cognitive
        assert f"[{term.term_id}]({source_url(source, term.path)})" in text
        assert f"[{page.heading}]({source_url(cognitive, page.path)})" in text
    assert "(related, defined)" in text
    assert "(close, defined)" in text
    assert "density operators. | — | — |" in text


def test_reader_crosswalk_rejects_removed_curated_target(registry):
    with pytest.raises(
        ConcordanceError, match="Unregistered notation crosswalk target"
    ):
        render_notation_crosswalk(load_concordance(registry))


@pytest.mark.parametrize(
    "raw",
    [
        "{",
        "[]",
        "{}",
        '{"schema_version": 1, "schema_version": 1}',
        '{"schema_version": NaN}',
        '{"schema_version": Infinity}',
        '{"schema_version": true}',
        '{"schema_version": 2}',
    ],
)
def test_invalid_json_and_schema_refuse(registry, raw):
    registry.write_text(raw)
    with pytest.raises(ConcordanceError):
        load_concordance(registry)


def test_invalid_encoding_and_oversized_registry_refuse(registry):
    for content in (b"\xff", b" " * (MAX_REGISTRY_BYTES + 1)):
        registry.write_bytes(content)
        with pytest.raises(ConcordanceError):
            load_concordance(registry)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(unknown=True),
        lambda d: d.update(mappings=[]),
        lambda d: d["mappings"].append(d["mappings"][0]),
        lambda d: d["sources"].pop("cognitive"),
        lambda d: d["sources"]["cognitive"].update(repository="Other/Repo"),
        lambda d: d["sources"]["cognitive"].update(revision="wrong"),
        lambda d: d["sources"]["cognitive"].update(files={"bad.md": "wrong"}),
        lambda d: d["mappings"][0].update(label="two\nlines"),
        lambda d: d["mappings"][0].update(label=" padded "),
        lambda d: d["mappings"][0].update(boundary=""),
        lambda d: d["mappings"][0].update(local_paths=["../escape"]),
        lambda d: d["mappings"][0].update(local_paths=["/absolute"]),
        lambda d: d["mappings"][0].update(local_paths=["a//b"]),
        lambda d: d["mappings"][0].update(local_paths=["a\\b"]),
        lambda d: d["mappings"][0].update(local_paths=["a:b"]),
        lambda d: d["mappings"][0].update(local_paths=["."]),
        lambda d: d["mappings"][0].update(local_paths=["same", "same"]),
        lambda d: d["mappings"][0]["ontology"].update(term_id="obo:ACTO_001"),
        lambda d: d["mappings"][0]["ontology"].update(path="unbound.json"),
        lambda d: d["mappings"][0]["cognitive"].update(path="unbound.md"),
        lambda d: d["mappings"][0]["ontology"].update(relation="equivalent"),
        lambda d: d["mappings"][0]["ontology"].update(
            relation="exact", qualification="label_only"
        ),
    ],
)
def test_malformed_crosswalk_cannot_acquire_valid_status(registry, mutate):
    change_registry(registry, mutate)
    with pytest.raises(ConcordanceError):
        load_concordance(registry)


def test_verified_source_checks_stdin_timeout_and_owner_hashes(source_fixture):
    registry, roots, files, calls = source_fixture
    receipts = verify_concordance_sources(load_concordance(registry), roots)
    assert {receipt.source for receipt in receipts} == set(roots)
    assert all(receipt.files for receipt in receipts)
    assert len(calls) == 2
    assert all(
        kwargs["stdin"] == subprocess.DEVNULL and kwargs["timeout"] == 10
        for _, kwargs in calls
    )
    assert all(command[3:] == ["rev-parse", "--verify", "HEAD"] for command, _ in calls)
    assert all(path.is_file() for path in files.values())


def test_missing_roots_and_unknown_roots_refuse(source_fixture):
    registry, roots, _, _ = source_fixture
    concordance = load_concordance(registry)
    with pytest.raises(ConcordanceError, match="exactly"):
        verify_concordance_sources(concordance, {})
    roots["cognitive"] = roots["cognitive"] / "absent"
    with pytest.raises(ConcordanceError, match="Missing source root"):
        verify_concordance_sources(concordance, roots)


@pytest.mark.parametrize("failure", ["timeout", "error", "wrong_revision"])
def test_unavailable_or_drifted_revision_never_matches(
    source_fixture, monkeypatch, failure
):
    registry, roots, _, _ = source_fixture

    def unavailable(command, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 10)
        if failure == "error":
            raise OSError("unavailable")
        return subprocess.CompletedProcess(command, 0, "0" * 40, "")

    monkeypatch.setattr("synthesis.ontology.subprocess.run", unavailable)
    with pytest.raises(ConcordanceError, match="revision"):
        verify_concordance_sources(load_concordance(registry), roots)


@pytest.mark.parametrize("failure", ["drift", "missing", "symlink", "oversize"])
def test_owner_bytes_cannot_be_replaced_by_apparent_success(source_fixture, failure):
    registry, roots, files, _ = source_fixture
    target = files["cognitive"]
    if failure == "drift":
        target.write_text("changed")
    elif failure == "missing":
        target.unlink()
    elif failure == "symlink":
        saved = target.with_name("saved.md")
        target.rename(saved)
        target.symlink_to(saved)
    else:
        target.write_bytes(b" " * (MAX_SOURCE_BYTES + 1))
    with pytest.raises(ConcordanceError):
        verify_concordance_sources(load_concordance(registry), roots)


@pytest.mark.parametrize(
    "failure",
    [
        "schema",
        "terms",
        "missing_id",
        "duplicate_id",
        "wrong_label",
        "qualification",
        "heading",
        "encoding",
    ],
)
def test_matching_hashes_still_require_correct_semantic_targets(
    source_fixture, failure
):
    registry, roots, files, _ = source_fixture
    target = files["active_inference_ontology"]
    vocabulary = json.loads(target.read_text())
    if failure == "schema":
        vocabulary["schema"] = "unknown"
    elif failure == "terms":
        vocabulary["terms"] = {}
    elif failure == "missing_id":
        vocabulary["terms"][0]["id"] = "term-unrelated"
    elif failure == "duplicate_id":
        vocabulary["terms"].append(vocabulary["terms"][0])
    elif failure == "wrong_label":
        vocabulary["terms"][0]["term"] = "Unrelated"
    elif failure == "qualification":
        vocabulary["terms"][0]["definitions"] = None
    elif failure == "heading":
        target = files["cognitive"]
        target.write_text("# Different heading\n")
    else:
        target = files["cognitive"]
        target.write_bytes(b"\xff")
    if failure not in {"heading", "encoding"}:
        target.write_text(json.dumps(vocabulary))
    key = (
        "cognitive"
        if failure in {"heading", "encoding"}
        else "active_inference_ontology"
    )
    change_registry(
        registry,
        lambda d: d["sources"][key].update(
            files={
                next(iter(d["sources"][key]["files"])): sha256(
                    target.read_bytes()
                ).hexdigest()
            }
        ),
    )
    with pytest.raises(ConcordanceError):
        verify_concordance_sources(load_concordance(registry), roots)


def test_markdown_table_escapes_pipes(registry):
    change_registry(registry, lambda d: d["mappings"][0].update(boundary="A | B"))
    assert "A \\| B" in render_concordance(load_concordance(registry))


def test_gnn_annotation_join_keeps_unresolved_terms_unassigned(tmp_path: Path) -> None:
    from synthesis.gnn_ontology import (
        BRIDGE,
        CANONICAL,
        DECLARATIONS,
        VOCABULARY,
        verify_model_annotations,
    )
    from synthesis.ontology import ConcordanceSource
    from synthesis.source_admission import SourceReceipt
    from synthesis.upstream import GNNModelMetadata

    def retain(name: str, value: object) -> tuple[str, str]:
        owner = tmp_path / name
        owner.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(value).encode()
        owner.write_bytes(content)
        return name, sha256(content).hexdigest()

    vocab = retain(VOCABULARY, {"HiddenState": {}, "LikelihoodMapping": {}})
    canonical = retain(
        CANONICAL,
        {
            "schema": "active-inference-ontology/source/v2",
            "terms": [{"id": "term-hidden-state", "term": "Hidden State"}],
        },
    )
    declared = retain(
        DECLARATIONS,
        {
            "schema": "active-inference-ontology/gnn-declared-labels/v1",
            "source": {
                "repository": "ActiveInferenceInstitute/Generalized_Notation_Notation",
                "path": VOCABULARY,
                "sha256": vocab[1],
                "commit": "a" * 40,
            },
            "labels": [
                {"label": label} for label in ("HiddenState", "LikelihoodMapping")
            ],
        },
    )
    bridge_content = {
        "schema": "active-inference-ontology/gnn-terms/v1",
        "source": {"path": CANONICAL, "sha256": canonical[1]},
        "declared": {
            "HiddenState": {
                "status": "resolved",
                "id": "term-hidden-state",
                "match": "normalized-label",
                "ontologyTerm": "Hidden State",
            },
            "LikelihoodMapping": {
                "status": "unresolved",
                "id": None,
                "match": None,
                "ontologyTerm": None,
            },
        },
    }
    bridge = retain(BRIDGE, bridge_content)
    ontology = ConcordanceSource(
        repository="ActiveInferenceInstitute/Active_Inference_Ontology",
        revision="b" * 40,
        files=dict((canonical, declared, bridge)),
    )
    gnn = SourceReceipt(str(tmp_path), "c" * 40, (vocab,))
    metadata = {
        "models/agent.md": GNNModelMetadata.model_construct(
            revision=gnn.revision,
            model_sha256="d" * 64,
            ontology_mapping={"s": "HiddenState", "A": "LikelihoodMapping"},
        )
    }
    result = verify_model_annotations(metadata, gnn, ontology, tmp_path)
    assert {row.variable: row.ontology_id for row in result.annotations} == {
        "A": None,
        "s": "term-hidden-state",
    }
    bridge_content["declared"]["LikelihoodMapping"]["id"] = "term-hidden-state"
    forged = retain(BRIDGE, bridge_content)
    edited = ontology.model_copy(update={"files": dict((canonical, declared, forged))})
    with pytest.raises(
        ConcordanceError, match="Unresolved ontology label has a target"
    ):
        verify_model_annotations(metadata, gnn, edited, tmp_path)
