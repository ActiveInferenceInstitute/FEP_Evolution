"""Optional hosted wrappers retain pinned cold-checkout and delegation contracts."""

import re
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from synthesis.software import load_software

ROOT = Path(__file__).resolve().parents[1]


class _Pin(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")
    repository: str
    revision: str


class _StudyPins(BaseModel):
    gnn: _Pin
    fep_formal: _Pin


class _TemplatePins(BaseModel):
    template: _Pin


class _ConcordancePins(BaseModel):
    sources: dict[str, _Pin]


def _workflow(name: str) -> str:
    return (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")


def _checkout_routes(text: str) -> dict[str, tuple[str, str]]:
    routes: dict[str, tuple[str, str]] = {}
    for block in text.split("      - uses: "):
        repository = re.search(r"^          repository: (\S+)$", block, re.MULTILINE)
        if repository is None:
            continue
        revision = re.search(r"^          ref: ([0-9a-f]{40})$", block, re.MULTILINE)
        path = re.search(r"^          path: (\S+)$", block, re.MULTILINE)
        assert revision is not None and path is not None
        assert repository.group(1) not in routes
        routes[repository.group(1)] = (revision.group(1), path.group(1))
    return routes


def test_project_workflows_keep_heavy_lanes_off_automatic_triggers() -> None:
    ci = _workflow("ci.yml")
    assert re.findall(r"^on:[^\n]*$", ci, re.MULTILINE) == ["on: workflow_dispatch"]
    lean = _workflow("lean-build.yml")
    expected_lean_header = (
        "\n".join(
            [
                "on:",
                "  workflow_dispatch:",
                "  # Pull-request qualification is opt-in through the ci:lean label; the job",
                "  # condition below skips the cold Lean build for every other label event.",
                "  pull_request:",
                "    types: [labeled]",
            ]
        )
        + "\n"
    )
    assert expected_lean_header in lean
    assert (
        "    if: github.event_name != 'pull_request' || github.event.label.name == 'ci:lean'\n"
        in lean
    )


def test_pull_request_advisory_workflow_is_path_filtered_to_two_legs() -> None:
    advisory = _workflow("pr-advisory.yml")
    assert "on:\n  pull_request:\n    paths:\n" in advisory
    for path in ("src/**", "scripts/**", "tests/**", "pyproject.toml", "uv.lock"):
        assert f"      - '{path}'\n" in advisory
    assert "      - '.github/workflows/pr-advisory.yml'\n" in advisory
    matrix = re.search(r"^        python: \[(.+)\]$", advisory, re.MULTILINE)
    assert matrix is not None
    assert re.findall(r"'([0-9]+\.[0-9]+)'", matrix.group(1)) == ["3.12", "3.15"]
    assert "    name: numerical-advisory (${{ matrix.python }})\n" in advisory
    assert (
        'uv sync --frozen --extra integration --group dev --python "${{ matrix.python }}"'
        in advisory
    )
    assert advisory.count("python -m scripts.verify") == 1
    assert re.search(
        r'uv run --frozen --no-sync --python "\$\{\{ matrix\.python \}\}"\s+'
        + r"python -m scripts\.verify numerical$",
        advisory,
        re.MULTILINE,
    )
    assert "GNN_ROOT: ${{ github.workspace }}/.upstream/gnn" in advisory
    assert all(
        command not in advisory for command in ("pytest", "ruff", "basedpyright")
    )


def test_hosted_setup_enables_the_uv_lockfile_cache() -> None:
    for name in ("ci.yml", "lean-build.yml", "pr-advisory.yml"):
        text = _workflow(name)
        assert (
            "          enable-cache: true\n          cache-dependency-glob: uv.lock\n"
            in text
        )


def test_native_cold_checkout_matches_all_five_admitted_source_pins() -> None:
    # Given independent source manifests used by runtime admission.
    study = _StudyPins.model_validate_json(
        (ROOT / "config/upstream_sources.json").read_bytes()
    )
    template = _TemplatePins.model_validate_json(
        (ROOT / "config/template_source.json").read_bytes()
    )
    concordance = _ConcordancePins.model_validate_json(
        (ROOT / "config/ontology_concordance.json").read_bytes()
    )
    expected = {
        study.gnn.repository: (study.gnn.revision, ".upstream/gnn"),
        study.fep_formal.repository: (
            study.fep_formal.revision,
            ".upstream/fep_formal",
        ),
        template.template.repository: (
            template.template.revision,
            ".upstream/template",
        ),
        **{
            pin.repository: (
                pin.revision,
                ".upstream/"
                + ("ontology" if key == "active_inference_ontology" else key),
            )
            for key, pin in concordance.sources.items()
        },
    }
    # When the workflow's actual checkout routes are read.
    routes = _checkout_routes(_workflow("lean-build.yml"))
    # Then no upstream is omitted or replaced by an unreviewed branch head.
    assert routes == expected


def test_native_admitted_roots_reach_the_reproduction_process() -> None:
    native = _workflow("lean-build.yml")
    step = native.split("      - name: Reproduce and verify required artifacts\n", 1)[
        1
    ].split("      - uses:", 1)[0]
    assert "PYTHONPATH: ${{ github.workspace }}/src" in native
    roots = {
        "GNN_ROOT": "gnn",
        "FEP_FORMAL_ROOT": "fep_formal",
        "FEP_TEMPLATE_ROOT": "template",
        "COGNITIVE_ROOT": "cognitive",
        "ACTIVE_INFERENCE_ONTOLOGY_ROOT": "ontology",
    }
    for variable, directory in roots.items():
        assert re.search(
            r"^          "
            + variable
            + r": \$\{\{ github.workspace \}\}/\.upstream/"
            + directory
            + r"$",
            step,
            re.MULTILINE,
        )


def test_native_python_is_the_exact_runtime_selected_for_receipts() -> None:
    native = _workflow("lean-build.yml")
    selected = load_software().python_version
    assert (ROOT / ".python-version").read_text(encoding="utf-8").strip() == selected
    assert 'python-version: "' + selected + '"' in native
    assert "python-version-file:" not in native


def test_portable_numerical_matrix_covers_each_supported_minor() -> None:
    numerical = _workflow("ci.yml")
    matrix = re.search(r"^        python: \[(.+)\]$", numerical, re.MULTILINE)
    assert matrix is not None
    versions = re.findall(r"'([0-9]+\.[0-9]+)'", matrix.group(1))
    latest_minor = int(load_software().python_version.split(".")[1])
    assert versions == [f"3.{minor}" for minor in range(12, latest_minor + 1)]
    assert (
        'uv sync --frozen --extra integration --group dev --python "${{ matrix.python }}"'
        in numerical
    )
    assert numerical.count("python -m scripts.verify") == 1
    assert re.search(
        r'uv run --frozen --no-sync --python "\$\{\{ matrix\.python \}\}"\s+'
        + r"python -m scripts\.verify numerical$",
        numerical,
        re.MULTILINE,
    )
    assert "GNN_ROOT: ${{ github.workspace }}/.upstream/gnn" in numerical
    assert all(
        command not in numerical for command in ("pytest", "ruff", "basedpyright")
    )


def test_cold_lean_materialization_preserves_manifests_and_all_existing_targets() -> (
    None
):
    native = _workflow("lean-build.yml")
    assert native.index("Freeze Lean dependency manifests") < native.index(
        "lake exe cache get"
    )
    assert native.index("sha256sum --check") > native.index(
        "lake --wfail build FepSketches."
    )
    for module in ("controlled_markov", "temporal_inference", "finite_markov_dynamics"):
        assert f"FepSketches.{module}" in native
    for command in (
        "lake --wfail build\n",
        "lake --wfail build langevin_simulator",
        "lake exe actinf_varsynth",
    ):
        assert command in native
    assert re.search(r"\blake\s+update\b", native) is None


def test_native_tools_are_admitted_before_rendering_without_distro_substitution() -> (
    None
):
    native = _workflow("lean-build.yml")
    assert native.index("python -m scripts.install_ci_native") < native.index(
        "python -m scripts.verify release"
    )
    assert native.count("python -m scripts.verify") == 1
    assert all(
        f"python -m scripts.{command}" not in native
        for command in ("reproduce", "check_receipt", "check_manuscript")
    )
    output = "${{ runner.temp }}/fep-evolution-native-release"
    assert f"FEP_OUTPUT_DIR: {output}" in native
    upload = native.split("actions/upload-artifact@", 1)[1]
    assert f"            {output}\n" in upload
    assert "fep-native-bootstrap.json" in upload
    assert re.search(r"apt-get[^\n]*(?:pandoc|texlive)", native) is None
    assert re.search(r"\btlmgr\s+(?:install|update)\b", native) is None


def test_hosted_workflows_do_not_persist_tokens_or_cancel_sibling_legs() -> None:
    for name in ("ci.yml", "lean-build.yml", "pr-advisory.yml"):
        text = _workflow(name)
        checkouts = text.count("uses: actions/checkout@")
        assert checkouts > 0
        assert text.count("          persist-credentials: false\n") == checkouts
        assert (
            "concurrency:\n  group: ${{ github.workflow }}-${{ github.ref }}\n" in text
        )
    assert "    strategy:\n      fail-fast: false\n" in _workflow("ci.yml")
