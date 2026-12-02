"""Tables of configured values in the docs, generated from their sources.

A doc states a configured value only inside a generated block::

    <!-- generated:NAME -->
    ...table...
    <!-- /generated:NAME -->

``NAME`` selects a generator below. A test requires every committed block to equal
its generated text, so a doc cannot keep a threshold, default or design value that
its configuration no longer holds. Run ``python -m synthesis.doc_tables`` from the
repository root with ``src`` on the path to rewrite the blocks after a change.
"""

import inspect
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Final, cast

from pydantic import JsonValue, TypeAdapter

from .doc_counts import MODEL_KINDS, build_counts
from .ecosystem_config import EcosystemConfig, load_ecosystem_config
from .ecosystem_figures import RESOURCE_LEVELS
from .ecosystem_passage import LANDMARK_HORIZON, PASSAGE_PROTOCOLS
from .ecosystem_simulation import EVENT_UNIFORMS
from .foraging_models import (
    BOUND_FRACTION,
    CUE_LAG_BINS,
    PROBABILITY_FLOOR,
    RULES,
    ForagingConfig,
    load_foraging_config,
    sign_test_p,
)
from .foraging_records import (
    LEADING_ROWS,
    ExclusionRules,
    load_patch_table,
    parse_session,
)
from .spm_reference import SPM_DATA_URL, SPM_REVISION
from .synaptic_config import load_synaptic_config

ROOT: Final = Path(__file__).resolve().parents[2]
PROVENANCE: Final = ROOT / "data/empirical/webb2025_provenance.json"
PATCHES: Final = ROOT / "data/empirical/webb2025_patches.npz"
CONTROLLER_MODEL: Final = ROOT / "models/ecosystem_agent.md"
ACTIONS: Final = ("harvest", "restore")
"""Action names of the ecosystem controller, in the order of their index."""
BLOCK: Final = re.compile(
    r"(?P<open><!-- generated:(?P<name>[a-z0-9-]+) -->\n)"
    + r"(?P<body>.*?)"
    + r"(?P<close><!-- /generated:(?P=name) -->)",
    re.DOTALL,
)
_JSON: Final = TypeAdapter(JsonValue)


class DocTableError(ValueError):
    """A generated block is unknown, duplicated or has no source value."""


def _number(value: float) -> str:
    return f"{value:g}"


def _text(value: JsonValue) -> str:
    """Compact text of a JSON value: shortest numerals, lists in brackets."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _number(value)
    if isinstance(value, list):
        return "[" + ", ".join(_text(item) for item in value) + "]"
    if value is None or isinstance(value, str):
        return str(value)
    raise DocTableError("Objects are not table cells")


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    width = len(header)
    if any(len(row) != width for row in rows):
        raise DocTableError("Table rows must match the header width")
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def exclusion_rule_defaults() -> str:
    """Thresholds of ``ExclusionRules`` and the parser, as their declared defaults."""
    rules = _JSON.validate_python(asdict(ExclusionRules()))
    if not isinstance(rules, dict):
        raise DocTableError("The exclusion rules are an object")
    parameters = inspect.signature(parse_session).parameters
    parser: dict[str, JsonValue] = {
        "tolerance_samples": cast(int, parameters["tolerance_samples"].default),
        "max_gap_s": cast(float, parameters["max_gap_s"].default),
    }
    return _table(
        ["Parameter", "Default"],
        [
            [f"`{name}`", _text(value)]
            for name, value in (*rules.items(), *parser.items())
        ],
    )


def foraging_configuration() -> str:
    """Every key of ``config/foraging.json`` with its configured value."""
    values = _JSON.validate_python(load_foraging_config().model_dump(mode="json"))
    if not isinstance(values, dict):
        raise DocTableError("The foraging configuration is an object")
    declared = tuple(ForagingConfig.model_fields)
    if tuple(values) != declared:
        raise DocTableError("The foraging configuration lost or reordered a key")
    return _table(
        ["Key", "Configured value"],
        [[f"`{key}`", _text(value)] for key, value in values.items()],
    )


def _provenance() -> Mapping[str, JsonValue]:
    value = _JSON.validate_json(PROVENANCE.read_bytes())
    if not isinstance(value, dict):
        raise DocTableError("The provenance record is an object")
    return value


def _count(value: JsonValue) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DocTableError("A provenance count is an integer")
    return value


def _mapping(value: JsonValue) -> Mapping[str, JsonValue]:
    if not isinstance(value, dict):
        raise DocTableError("A provenance block is an object")
    return value


def foraging_published_comparison() -> str:
    """Counts of the derived table beside the counts that the authors report."""
    comparison = _mapping(_provenance()["authors_comparison"])
    first = _count(comparison["first_session"])
    later = _mapping(comparison["from_first_session"])
    rows = [
        [
            "Derived table, all sessions",
            str(_count(comparison["table_sessions"])),
            f"{_count(comparison['table_patches']):,}",
        ],
        [
            f"Derived table, sessions {first} and later, flagged outliers kept",
            str(_count(later["sessions"])),
            f"{_count(later['patches_outliers_flagged']):,}",
        ],
        [
            f"Derived table, sessions {first} and later, flagged outliers dropped",
            str(_count(later["sessions"])),
            f"{_count(later['patches_outliers_dropped']):,}",
        ],
    ]
    published = comparison["published"]
    if not isinstance(published, list):
        raise DocTableError("Published counts are a list")
    for entry in published:
        record = _mapping(entry)
        source = record["source"]
        if not isinstance(source, str):
            raise DocTableError("A published count names its source")
        rows.append(
            [
                source,
                str(_count(record["sessions"])),
                f"{_count(record['patches']):,}",
            ]
        )
    return _table(["Counts", "Sessions", "Patches"], rows)


def ecosystem_configuration() -> str:
    """Declared two-agent design: run size, resource law, offspring law and costs."""
    config: EcosystemConfig = load_ecosystem_config()
    resource = RESOURCE_LEVELS
    run = _table(
        ["Setting", "Value"],
        [
            ["`seed`", str(config.seed)],
            ["`generations`", str(config.generations)],
            ["`replicates`", str(config.replicates)],
            [
                "`initial_resource`",
                f"{resource[config.initial_resource]} ({config.initial_resource})",
            ],
            ["`initial_type1_count`", str(config.initial_type1_count)],
            [
                "`precision` by inherited type",
                ", ".join(_number(value) for value in config.precision),
            ],
        ],
    )
    abundance = _table(
        [
            "Current resource",
            *(f"{n} restorer{'' if n == 1 else 's'}" for n in range(3)),
        ],
        [
            [resource[state], *(_number(value) for value in row)]
            for state, row in enumerate(config.abundance_probability)
        ],
    )
    offspring = _table(
        ["Offspring factor R", *(f"{name} ({i})" for i, name in enumerate(ACTIONS))],
        [
            [
                f"next resource {resource[state]}",
                *(_number(value) for value in row),
            ]
            for state, row in enumerate(config.reproduction)
        ]
        + [["`action_cost`", *(_number(value) for value in config.action_cost)]],
    )
    return "\n\n".join(
        (
            run,
            "Probability of a replete next resource, by current resource and "
            + "number of restorers:\n\n"
            + abundance,
            offspring,
        )
    )


def ecosystem_controller() -> str:
    """Arrays authored in the GNN ``InitialParameterization`` of the controller."""
    text = CONTROLLER_MODEL.read_text(encoding="utf-8")
    section = re.search(
        r"^## InitialParameterization\s*$(?P<body>.*?)(?=^## |\Z)",
        text,
        re.DOTALL | re.MULTILINE,
    )
    if section is None:
        raise DocTableError("The controller model has no InitialParameterization")
    rows: list[list[str]] = []
    for match in re.finditer(
        r"^(?P<name>[A-Z]) = (?P<value>.+)$", section["body"], re.MULTILINE
    ):
        rows.append(
            [
                f"`{match['name']}`",
                "`" + _text(_JSON.validate_json(match["value"])) + "`",
            ]
        )
    if not rows:
        raise DocTableError("The controller model authors no arrays")
    return _table(["Array", "Authored value"], rows)


def _sessions() -> list[Mapping[str, JsonValue]]:
    sessions = _provenance()["sessions"]
    if not isinstance(sessions, list):
        raise DocTableError("The provenance sessions are a list")
    return [_mapping(entry) for entry in sessions]


def _set_text(values: Sequence[int]) -> str:
    return "{" + ", ".join(map(str, sorted(set(values)))) + "}"


def foraging_model_constants() -> str:
    """Counts and small constants of the model comparison, from code and the table."""
    animals = len(load_patch_table(PATCHES).animals)
    floor = Fraction(sign_test_p(animals, 0)).limit_denominator(1 << animals)
    return _table(
        ["Quantity", "Value"],
        [
            ["Rules compared", str(len(RULES))],
            ["Cue-lag bins read by rule C", str(CUE_LAG_BINS)],
            ["Animals in the patch table", str(animals)],
            [
                "Smallest two-sided sign-test p-value over animals, no ties",
                str(floor),
            ],
            ["Probability floor of a clipped forecast", _number(PROBABILITY_FLOOR)],
            [
                "Range fraction within which a rule B parameter is at a bound",
                _number(BOUND_FRACTION),
            ],
        ],
    )


def foraging_thinning_factors() -> str:
    """Reward volume over drip volume (`L`) of the patch table, by session range."""
    table = load_patch_table(PATCHES)
    first = load_foraging_config().min_session
    thinning: list[int] = []
    sessions: list[int] = []
    for index in range(table.size):
        sessions.append(int(table.session.item(index)))
        ratio = Fraction(table.reward_volume_ul.item(index)).limit_denominator(
            1000
        ) / Fraction(table.drip_volume_ul.item(index)).limit_denominator(1000)
        if ratio.denominator != 1:
            raise DocTableError("Reward volume is not a whole multiple of the drip")
        thinning.append(ratio.numerator)
    primary = {
        value
        for value, session in zip(thinning, sessions, strict=True)
        if session >= first
    }
    early = {
        value
        for value, session in zip(thinning, sessions, strict=True)
        if session < first
    }
    rows = [
        ["Every session of the table", _set_text(thinning)],
        [f"Primary range, sessions {first} and later", _set_text(list(primary))],
        [
            f"Only before session {first}",
            _set_text(list(early - primary)),
        ],
    ]
    volumes = sorted(
        {
            (table.reward_volume_ul.item(i), table.drip_volume_ul.item(i), value)
            for i, value in enumerate(thinning)
            if value in early - primary
        }
    )
    rows.extend(
        [
            f"`L` = {value}, reservoir and drip volume (uL)",
            f"{_number(r)} and {_number(d)}",
        ]
        for r, d, value in volumes
    )
    return _table(["Sessions", "Values of `L`"], rows)


def foraging_parser_constants() -> str:
    """Sampling period and start-up window of the raw records, from the provenance."""
    rates: set[float] = set()
    dropped: set[int] = set()
    for session in _sessions():
        diagnostics = session["diagnostics"]
        if diagnostics is None:
            continue
        found = _mapping(diagnostics)
        rate = found["sampling_hz"]
        if isinstance(rate, bool) or not isinstance(rate, int | float):
            raise DocTableError("A sampling rate is a number")
        rates.add(float(rate))
        dropped.add(_count(found["leading_rows_dropped"]))
    if len(rates) != 1:
        raise DocTableError("The raw records mix sampling rates")
    period_ms = 1000 / next(iter(rates))
    return _table(
        ["Quantity", "Value"],
        [
            ["Sampling period of the raw data files (ms)", _number(period_ms)],
            ["Leading rows examined for start-up artifacts", str(LEADING_ROWS)],
            [
                "Leading rows dropped in a session, as observed",
                _set_text(list(dropped)),
            ],
        ],
    )


def foraging_identity_conflicts() -> str:
    """Sessions whose archive path and `Info` disagree, with the recorded note."""
    rows = [
        [str(session["animal"]), str(session["session"]), str(session["identity_note"])]
        for session in _sessions()
        if session["reason"] == "identity_conflict"
    ]
    return _table(["Archive animal", "Session", "Recorded note"], rows)


def _controller_arrays() -> dict[str, JsonValue]:
    text = CONTROLLER_MODEL.read_text(encoding="utf-8")
    return {
        match["name"]: _JSON.validate_json(match["value"])
        for match in re.finditer(
            r"^(?P<name>[A-Z]) = (?P<value>.+)$", text, re.MULTILINE
        )
    }


def _length(value: JsonValue) -> int:
    if not isinstance(value, list):
        raise DocTableError("A controller array is a list")
    return len(value)


def _checked_uniforms(agents: int) -> int:
    """The sampler's uniforms per generation, which must match its event layout."""
    if EVENT_UNIFORMS != 3 * agents + 1:
        raise DocTableError("The sampler's uniforms do not match the individuals")
    return EVENT_UNIFORMS


def ecosystem_design_counts() -> str:
    """Counts of the two-agent design, from the configuration and controller arrays."""
    config = load_ecosystem_config()
    arrays = _controller_arrays()
    resources = len(config.abundance_probability)
    agents = len(config.abundance_probability[0]) - 1
    cues = _length(arrays["A"])
    actions = _length(_first(_first(arrays["B"])))
    horizon = min(config.generations, LANDMARK_HORIZON)
    synaptic = load_synaptic_config(ROOT / "config/synaptic.json")
    return _table(
        ["Quantity", "Value", "Derivation"],
        [
            [
                "Exchangeable individuals",
                str(agents),
                "Restorer-count columns minus one",
            ],
            ["Resource states", str(resources), "Rows of the abundance table"],
            [
                "Population states",
                str(resources * (agents + 1)),
                "Resource states times the possible counts of the first type",
            ],
            [
                "Shared uniforms per replicate and generation",
                str(_checked_uniforms(agents)),
                "One cue, one action and one parent choice per individual, plus one "
                + "resource transition",
            ],
            ["Native posterior calls", str(cues), "One per cue outcome"],
            [
                "Native action-score calls",
                str(cues * actions),
                "Cue outcomes times actions",
            ],
            [
                "First-passage protocols",
                str(len(PASSAGE_PROTOCOLS)),
                "`PASSAGE_PROTOCOLS`",
            ],
            [
                "Landmark horizon of this configuration",
                str(horizon),
                "Smaller of `LANDMARK_HORIZON` and the generations",
            ],
            ["Synaptic phases", str(synaptic.pools), "`pools`"],
            [
                "Synaptic Gaussian channels",
                str(synaptic.pools * synaptic.contacts_per_pool),
                "`pools` times `contacts_per_pool`",
            ],
        ],
    )


def _config_records(name: str, key: str) -> list[Mapping[str, JsonValue]]:
    record = _mapping(_JSON.validate_json((ROOT / "config" / name).read_bytes()))
    entries = record[key]
    if not isinstance(entries, list):
        raise DocTableError(f"{name} {key} is a list")
    return [_mapping(entry) for entry in entries]


def _field(record: Mapping[str, JsonValue], key: str) -> str:
    value = record[key]
    if not isinstance(value, str):
        raise DocTableError(f"{key} is text")
    return value


def software_tools() -> str:
    """Selected tools and their selection policy, from ``software_sources.json``."""
    return _table(
        ["Tool", "Selected version", "Policy"],
        [
            [
                f"[{_field(tool, 'name')}]({_field(tool, 'authority')})",
                f"`{_field(tool, 'version')}`",
                f"`{_field(tool, 'policy')}`",
            ]
            for tool in _config_records("software_sources.json", "tools")
        ],
    )


def software_packages() -> str:
    """Selected package releases, from ``software_sources.json``."""
    return _table(
        ["Package", "Selected version", "Declared Python requirement"],
        [
            [
                f"[{_field(item, 'name')}]({_field(item, 'metadata_url')})",
                f"`{_field(item, 'selected_version')}`",
                f"`{_field(item, 'requires_python')}`",
            ]
            for item in _config_records("software_sources.json", "packages")
        ],
    )


def upstream_pins() -> str:
    """Admitted upstream sources, from the counts record of the pin files."""
    up = build_counts().upstream
    rows: list[list[str]] = []
    for label, pin in (
        ("GNN", up.gnn),
        ("fep_formal", up.fep_formal),
        ("Active Inference Ontology", up.ontology),
        ("cognitive", up.cognitive),
        ("docxology/template", up.template),
    ):
        rows.append(
            [
                f"[{label}](https://github.com/{pin.repository}/tree/{pin.revision})",
                f"`{pin.revision}`",
                f"`{pin.version}`" if pin.version else "recorded by revision only",
            ]
        )
    return _table(["Source", "Admitted commit", "Declared version"], rows)


CONCORDANCE_ROLES: Final = {
    "active_inference_ontology": (
        "Active Inference Ontology",
        "Controlled vocabulary, with its canonical source schema and content release",
    ),
    "cognitive": (
        "cognitive",
        "Document and heading references for conceptual comparison",
    ),
}
"""Reader label and role of each source that the concordance registry binds."""


def _pinned_link(repository: str, revision: str, path: str, label: str) -> str:
    return f"[`{label}`](https://github.com/{repository}/blob/{revision}/{path})"


def _concordance_sources() -> Mapping[str, Mapping[str, JsonValue]]:
    record = _mapping(
        _JSON.validate_json((ROOT / "config/ontology_concordance.json").read_bytes())
    )
    return {key: _mapping(value) for key, value in _mapping(record["sources"]).items()}


def concordance_sources() -> str:
    """Sources of the concordance registry with their inspected revisions."""
    rows: list[list[str]] = []
    for key, source in _concordance_sources().items():
        label, role = CONCORDANCE_ROLES[key]
        repository, revision = _field(source, "repository"), _field(source, "revision")
        rows.append(
            [
                f"[{label}](https://github.com/{repository}/tree/{revision})",
                f"`{revision}`",
                role,
            ]
        )
    return _table(["Source", "Inspected revision", "Role"], rows)


def concordance_files() -> str:
    """Every inspected file of the concordance sources, linked at its pinned commit."""
    rows: list[list[str]] = []
    for key, source in _concordance_sources().items():
        repository, revision = _field(source, "repository"), _field(source, "revision")
        files = _mapping(source["files"])
        rows.extend(
            [CONCORDANCE_ROLES[key][0], _pinned_link(repository, revision, path, path)]
            for path in files
        )
    return _table(["Source", "Inspected file at the pinned commit"], rows)


def fep_formal_files() -> str:
    """Lean modules and the citation file of the admitted ``fep_formal`` revision."""
    pin = build_counts().upstream.fep_formal
    record = _mapping(
        _JSON.validate_json((ROOT / "config/upstream_sources.json").read_bytes())
    )
    paths = [
        path
        for path in _mapping(_mapping(record["fep_formal"])["sha256"])
        if path.startswith("lean/FepSketches/") or path == "CITATION.cff"
    ]
    return _table(
        ["Admitted file"],
        [[_pinned_link(pin.repository, pin.revision, path, path)] for path in paths],
    )


def gnn_extractor_files() -> str:
    """Extractor sources of the admitted GNN revision, linked at the pinned commit."""
    pin = build_counts().upstream.gnn
    record = _mapping(
        _JSON.validate_json((ROOT / "config/upstream_sources.json").read_bytes())
    )
    paths = [
        path
        for path in _mapping(_mapping(record["gnn"])["sha256"])
        if path.startswith("src/gnn/extract/")
    ]
    return _table(
        ["Admitted extractor file"],
        [[_pinned_link(pin.repository, pin.revision, path, path)] for path in paths],
    )


def spm_sources() -> str:
    """The pinned SPM revision and the reference files linked at it."""
    prefix = f"https://github.com/spm/spm/blob/{SPM_REVISION}/"
    record = _mapping(
        _JSON.validate_json((ROOT / "docs/rg-source-provenance.json").read_bytes())
    )
    records = record["source_records"]
    if not isinstance(records, list):
        raise DocTableError("source records are a list")
    paths = [
        url.removeprefix(prefix)
        for item in records
        if (url := _field(_mapping(item), "source_url")).startswith(prefix)
    ]
    data_path = SPM_DATA_URL.split(SPM_REVISION + "/", 1)[1]
    paths.append(data_path)
    rows = [[f"`{SPM_REVISION}`", "Pinned `spm/spm` commit"]]
    rows.extend(
        [_pinned_link("spm/spm", SPM_REVISION, path, path), "Reference file"]
        for path in sorted(paths)
    )
    return _table(["Pin or file", "Role"], rows)


def model_kinds() -> str:
    """Authored models by the kind that the all-model audit dispatches on."""
    models = build_counts().models
    return _table(
        ["GNN section", "Authored files", "Audit treatment"],
        [
            [f"`{kind}`", str(models.by_kind[kind]), meaning]
            for kind, meaning in MODEL_KINDS.items()
        ],
    )


def model_inventory() -> str:
    """Every authored model file with its kind."""
    models = build_counts().models
    return _table(
        ["Authored file", "GNN section"],
        [[f"[`{m.file}`](../../{m.file})", f"`{m.kind}`"] for m in models.files],
    )


def concordance_domains() -> str:
    """Domains of the registry with their shared decimal suffix and sources."""
    rows: list[list[str]] = []
    for offset, domain in enumerate(
        _config_records("concordance_domains.json", "domains"), start=2
    ):
        rows.append(
            [
                _field(domain, "title"),
                f"`.{offset}`",
                f"`{_field(domain, 'methods')}`",
                f"`{_field(domain, 'results')}`",
            ]
        )
    return _table(
        ["Shared domain", "Decimal suffix", "Methods source", "Results source"], rows
    )


def native_ci_closure() -> str:
    """Renderer archives of the cold Linux setup, from ``ci_native_tools.json``."""
    return _table(
        ["Component", "Version", "Upstream asset"],
        [
            [
                f"`{_field(item, 'name')}`",
                f"`{_field(item, 'version')}`",
                f"[release]({_field(item, 'authority')})",
            ]
            for item in _config_records("ci_native_tools.json", "archives")
        ],
    )


def _first(value: JsonValue) -> JsonValue:
    if not isinstance(value, list) or not value:
        raise DocTableError("A controller array is a nonempty list")
    return value[0]


GENERATORS: Final[dict[str, Callable[[], str]]] = {
    "concordance-domains": concordance_domains,
    "concordance-files": concordance_files,
    "concordance-sources": concordance_sources,
    "ecosystem-configuration": ecosystem_configuration,
    "ecosystem-controller": ecosystem_controller,
    "ecosystem-design-counts": ecosystem_design_counts,
    "fep-formal-files": fep_formal_files,
    "foraging-configuration": foraging_configuration,
    "foraging-exclusion-defaults": exclusion_rule_defaults,
    "foraging-identity-conflicts": foraging_identity_conflicts,
    "foraging-model-constants": foraging_model_constants,
    "foraging-parser-constants": foraging_parser_constants,
    "foraging-published-comparison": foraging_published_comparison,
    "foraging-thinning-factors": foraging_thinning_factors,
    "gnn-extractor-files": gnn_extractor_files,
    "model-inventory": model_inventory,
    "model-kinds": model_kinds,
    "native-ci-closure": native_ci_closure,
    "software-packages": software_packages,
    "spm-sources": spm_sources,
    "software-tools": software_tools,
    "upstream-pins": upstream_pins,
}
DOCS: Final = (
    "docs/reproduction/current-reproduction.md",
    "docs/research/methods/ecosystem-methods.md",
    "docs/research/methods/foraging-models.md",
    "docs/research/methods/foraging-records.md",
    "docs/reproduction/gnn-current-integration.md",
    "docs/research/scholarship/evolutionary-scholarship.md",
    "docs/manuscript/imrad-structure.md",
    "docs/development/native-ci.md",
    "docs/reproduction/ontology-concordance.md",
    "docs/reproduction/variational-synthesis-reproduction-map.md",
)


def block_names(text: str) -> tuple[str, ...]:
    """Names of the generated blocks of a doc, in order."""
    return tuple(match["name"] for match in BLOCK.finditer(text))


def render(text: str) -> str:
    """The doc with every generated block replaced by its generated table."""
    names = block_names(text)
    if len(set(names)) != len(names):
        raise DocTableError("A generated block appears twice in one doc")

    def fill(match: re.Match[str]) -> str:
        generator = GENERATORS.get(match["name"])
        if generator is None:
            raise DocTableError("Unknown generated block: " + match["name"])
        return match["open"] + generator() + "\n" + match["close"]

    return BLOCK.sub(fill, text)


def main(root: Path = ROOT) -> int:
    """Rewrite every doc whose generated blocks differ from their sources."""
    for name in DOCS:
        path = root / name
        old = path.read_text(encoding="utf-8")
        new = render(old)
        if new != old:
            _ = path.write_text(new, encoding="utf-8")
            _ = sys.stdout.write(f"rewrote {name}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
