import json
from typing import Final

from pydantic import JsonValue

from .biological_settings import BiologicalSettingsResult
from .manuscript import ManuscriptValue
from .table_format import exact_decimals, fixed


def _render(value: JsonValue) -> str:
    if isinstance(value, float):
        return f"{value:.8g}"
    if isinstance(value, list):
        return "[" + ", ".join(_render(item) for item in value) + "]"
    if isinstance(value, str):
        return value.replace("|", r"\|").replace("\n", " ")
    return json.dumps(value, allow_nan=False).replace("|", r"\|")


MINUS = "\u2212"
SMALL = 1e-3
"""Magnitudes below this print in scientific notation, all others in fixed."""
TABLE_SEPARATOR = "|:" + "-" * 34 + "|:" + "-" * 64 + "|"
"""Equal, full-width pipe-table columns: the line is longer than the page width."""


def _number(value: float) -> str:
    """Four fixed decimals, or three-decimal scientific below the cutoff."""
    if value == 0:
        return "0"
    text = f"{value:.3e}" if abs(value) < SMALL else f"{value:.4f}".rstrip("0")
    return text.rstrip(".").replace("-", MINUS)


def _cell(value: JsonValue) -> str:
    """Table cell: rounded numbers, lists as tuples and matrices as row groups."""
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return json.dumps(value, allow_nan=False)
    if isinstance(value, float):
        return _number(value)
    if isinstance(value, str):
        return value.replace("|", r"\|").replace("\n", " ").replace("_", " ")
    if isinstance(value, list):
        if value and all(isinstance(item, list) for item in value):
            return "; ".join(_cell(item) for item in value)
        return "(" + ", ".join(_cell(item) for item in value) + ")"
    raise TypeError("Table cells hold scalars and lists")


def _label(parts: list[str]) -> str:
    return ", ".join(part.replace("_", " ") for part in parts)


def _rows(value: JsonValue, prefix: tuple[str, ...] = ()) -> list[str]:
    if isinstance(value, dict):
        return [
            row for key, item in value.items() for row in _rows(item, (*prefix, key))
        ]
    return [f"| {_label(list(prefix))} | {_cell(value)} |"]


RESULT_SEPARATOR: Final = (
    "|:" + "-" * 26 + "|:" + "-" * 44 + ("|" + "-" * 13 + ":") * 2 + "|"
)
"""Full-width columns that leave room for an arm and a trait name in one cell."""
TRAIT_COLUMNS: Final = {"beta": "Selection gradient"}
"""Column titles for per-trait settings whose key is a bare symbol name."""


def _separator(columns: int) -> str:
    """Pipe-table separator: a wide name column, then equal right-aligned values."""
    if columns == 2:
        return TABLE_SEPARATOR
    width = 64 // (columns - 1)
    return "|:" + "-" * 34 + ("|" + "-" * (width - 1) + ":") * (columns - 1) + "|"


def _numbers(value: JsonValue, name: str) -> list[float]:
    """A JSON list of finite numbers."""
    if not isinstance(value, list):
        raise TypeError("Expected a numeric list: " + name)
    numbers: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError("Expected a numeric list: " + name)
        numbers.append(float(item))
    return numbers


def _matrix(value: JsonValue, size: int, name: str) -> list[list[float]]:
    """A square JSON matrix of finite numbers, one inner list per named trait."""
    if not isinstance(value, list) or len(value) != size:
        raise TypeError("Expected a square matrix over the named traits: " + name)
    rows = [_numbers(row, name) for row in value]
    if any(len(row) != size for row in rows):
        raise TypeError("Expected a square matrix over the named traits: " + name)
    return rows


def _trait_names(config: dict[str, JsonValue]) -> tuple[str, ...]:
    """Trait names of the life-history configuration, as printed in tables."""
    context = config.get("life_history")
    traits = context.get("traits") if isinstance(context, dict) else None
    if (
        not isinstance(traits, list)
        or not traits
        or not all(isinstance(trait, str) for trait in traits)
    ):
        raise TypeError("Life-history configuration must name its traits")
    return tuple(str(trait).replace("_", " ") for trait in traits)


def _named_table(
    corner: str,
    names: tuple[str, ...],
    columns: tuple[tuple[str, list[float], int], ...],
) -> str:
    """One row per name and one column per quantity, each with its own decimals."""
    for title, values, _ in columns:
        if len(values) != len(names):
            raise TypeError("Column must hold one value per named row: " + title)
    rows = [
        "| " + " | ".join((corner, *(title for title, _, _ in columns))) + " |",
        _separator(len(columns) + 1),
    ]
    for index, name in enumerate(names):
        cells = (fixed(values[index], decimals) for _, values, decimals in columns)
        rows.append("| " + " | ".join((name, *cells)) + " |")
    return "\n".join(rows)


def _trait_results(data: dict[str, JsonValue], traits: tuple[str, ...]) -> str:
    """Computed trait vectors: a row per named trait, a column per quantity."""
    return _named_table(
        "Trait",
        traits,
        tuple(
            (key.replace("_", " ").capitalize(), _numbers(value, key), 4)
            for key, value in data.items()
        ),
    )


def _sentence_list(items: list[str]) -> str:
    """Join items as prose: ``a``, ``a and b``, ``a, b and c``."""
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _leaves(value: JsonValue) -> list[JsonValue]:
    """Row-major scalars of a nested list, in the order the arrays are stored."""
    if isinstance(value, list):
        return [leaf for item in value for leaf in _leaves(item)]
    return [value]


def _named_vector(traits: tuple[str, ...], name: str, value: JsonValue) -> str | None:
    """One value per named trait as prose, or None for a scalar or a matrix.

    A vector over the traits prints as ``trait value`` entries, so an inline token
    names what each component is rather than relying on position. A vector of the
    wrong length is an inconsistent configuration and raises.
    """
    if not isinstance(value, list) or any(isinstance(item, list) for item in value):
        return None
    if len(value) != len(traits):
        raise TypeError("A per-trait vector must name every trait: " + name)
    if all(isinstance(item, str) for item in value):
        return _sentence_list([str(item).replace("_", " ") for item in value])
    return _sentence_list(
        [f"{trait} {_render(item)}" for trait, item in zip(traits, value, strict=True)]
    )


def _life_history_configuration(
    settings: dict[str, JsonValue], traits: tuple[str, ...]
) -> list[str]:
    """Scalar settings, then per-trait vectors, then one table per trait matrix."""
    scalars: dict[str, JsonValue] = {
        key: value
        for key, value in settings.items()
        if key != "traits" and not isinstance(value, list)
    }
    vectors = {
        key: _numbers(value, key)
        for key, value in settings.items()
        if key != "traits"
        and isinstance(value, list)
        and not any(isinstance(item, list) for item in value)
    }
    matrices = {
        key: _matrix(value, len(traits), key)
        for key, value in settings.items()
        if isinstance(value, list) and any(isinstance(item, list) for item in value)
    }
    tables: list[tuple[str, str, str]] = [
        (
            "Configured settings of the life history context.",
            "bio-config-life-history",
            "| Setting | Configured value |\n"
            + TABLE_SEPARATOR
            + "\n"
            + "\n".join(_rows(scalars)),
        ),
        (
            "Configured per-trait settings of the life history context, with a row per named trait.",
            "bio-config-life-history-traits",
            _named_table(
                "Trait",
                traits,
                tuple(
                    (
                        TRAIT_COLUMNS.get(key, key.replace("_", " ").capitalize()),
                        values,
                        exact_decimals(values),
                    )
                    for key, values in vectors.items()
                ),
            ),
        ),
    ]
    for key, rows in matrices.items():
        every = [value for row in rows for value in row]
        decimals = exact_decimals(every)
        tables.append(
            (
                "Configured "
                + key.replace("_", " ")
                + " of the named life history traits.",
                "bio-config-life-history-" + key.replace("_", "-"),
                _named_table(
                    "Trait",
                    traits,
                    tuple(
                        (trait, [row[column] for row in rows], decimals)
                        for column, trait in enumerate(traits)
                    ),
                ),
            )
        )
    callouts = [f"\\autoref{{tbl:{label}}}" for _, label, _ in tables[1:]]
    return [
        "The named traits are "
        + ", ".join(traits[:-1])
        + " and "
        + traits[-1]
        + ". "
        + ", ".join(callouts[:-1])
        + " and "
        + callouts[-1]
        + " give the per-trait settings and the covariance matrices of these traits.",
        *(
            f"{table}\n\n: {caption} {{#tbl:{label}}}"
            for caption, label, table in tables
        ),
    ]


def _inline(context: str, traits: tuple[str, ...], name: str, value: JsonValue) -> str:
    """Inline token text: life-history trait vectors name their traits."""
    if context == "life_history":
        named = _named_vector(traits, context + "." + name, value)
        if named is not None:
            return named
    return _render(value)


def biological_values(result: BiologicalSettingsResult) -> tuple[ManuscriptValue, ...]:
    config = result.summary.get("config")
    if not isinstance(config, dict):
        raise TypeError("Biological settings must retain their configuration")
    configuration: list[str] = []
    values: list[ManuscriptValue] = []
    traits = _trait_names(config)
    for context in ("microbial", "phenology", "life_history", "active_inference"):
        data = result.summary.get(context)
        settings = config.get(context)
        if not isinstance(data, dict) or not isinstance(settings, dict):
            raise TypeError("Missing biological context: " + context)
        title = context.replace("_", " ").capitalize()
        if context == "life_history":
            result_table = _trait_results(data, traits)
            blocks = _life_history_configuration(settings, traits)
            configuration.append("### " + title + "\n\n" + "\n\n".join(blocks))
        else:
            result_table = (
                "| Quantity | Synthetic result |\n"
                + TABLE_SEPARATOR
                + "\n"
                + "\n".join(_rows(data))
            )
            configuration.append(
                "### "
                + title
                + "\n\n| Setting | Configured value |\n"
                + TABLE_SEPARATOR
                + "\n"
                + "\n".join(_rows(settings))
                + f"\n\n: Configured settings of the {title.lower()} context. "
                + "{#tbl:bio-config-"
                + context.replace("_", "-")
                + "}"
            )
        values.append(
            ManuscriptValue(
                "bio.table." + context,
                result_table,
                f"biological_settings.json:{context}",
            )
        )
        for key, value in data.items():
            values.append(
                ManuscriptValue(
                    "bio." + context + "." + key,
                    _inline(context, traits, key, value),
                    f"biological_settings.json:{context}.{key}",
                )
            )
        for key, value in settings.items():
            if not isinstance(value, dict):
                values.append(
                    ManuscriptValue(
                        "bio.config." + context + "." + key,
                        _inline(context, traits, key, value),
                        f"config/biological_settings.json:{context}.{key}",
                    )
                )
    values.extend(
        (
            ManuscriptValue(
                "bio.configuration",
                "\n\n".join(configuration),
                "biological_settings.json:config",
            ),
        )
    )
    return tuple(values)


ARM_LABELS: Final[dict[str, tuple[str, ...]]] = {
    "life_history_responses": (
        "full genetic covariance",
        "diagonal genetic covariance",
    ),
    "microbial_endpoint": ("selection and mutation", "selection only", "mutation only"),
}
"""Arm order of the replicated simulation, fixed by its construction."""


LIFE_HISTORY_SUMMARIES: Final = (
    "life_history_paired_difference",
    "life_history_responses",
)
"""Retained summaries whose components are traits, alone or within an arm."""


def _components(
    key: str, biological: dict[str, JsonValue], size: int
) -> tuple[tuple[str, str], ...]:
    """Name each retained component of a summary vector as (arm, trait or carrier)."""
    if key in LIFE_HISTORY_SUMMARIES:
        traits = _trait_names(biological)
        arms = ARM_LABELS.get(key, ("",))
        return tuple((arm, trait) for arm in arms for trait in traits)
    if key == "forager_endpoint":
        context = biological.get("active_inference")
        carriers = context.get("precisions") if isinstance(context, dict) else None
        names = tuple(f"precision {value:g}" for value in _numbers(carriers, key))
        return tuple(("", name) for name in names)
    if key == "microbial_endpoint":
        return tuple((arm, "") for arm in ARM_LABELS[key])
    return tuple(("", "") for _ in range(size))


def _flat(value: JsonValue, name: str) -> list[float]:
    """Flatten a scalar, vector or matrix of numbers in row-major order."""
    if isinstance(value, list):
        if any(isinstance(item, list) for item in value):
            return [number for item in value for number in _flat(item, name)]
        return _numbers(value, name)
    return _numbers([value], name)


def _ensemble_results(
    responses: dict[str, JsonValue], biological: dict[str, JsonValue]
) -> str:
    """Mean and Monte Carlo standard error of each retained response component."""
    rows = [
        "| Quantity | Component | Mean | MCSE |",
        RESULT_SEPARATOR,
    ]
    for key, summary in responses.items():
        if key == "effective_parent_counts":
            continue
        if not isinstance(summary, dict):
            raise TypeError("Biological ensemble response summary must be an object")
        mean, error = _flat(summary.get("mean"), key), _flat(summary.get("mcse"), key)
        names = _components(key, biological, len(mean))
        if not len(mean) == len(error) == len(names):
            raise TypeError("Ensemble components must match their summaries: " + key)
        for (arm, trait), center, spread in zip(names, mean, error, strict=True):
            label = ", ".join(part for part in (arm, trait) if part) or "—"
            rows.append(
                "| "
                + " | ".join(
                    (key.replace("_", " "), label, fixed(center, 4), fixed(spread, 4))
                )
                + " |"
            )
    return "\n".join(rows)


def _parent_counts(responses: dict[str, JsonValue]) -> str:
    """Minimum and median effective parent count of each quantitative context."""
    counts = responses.get("effective_parent_counts")
    if not isinstance(counts, dict):
        raise TypeError("Effective parent counts must be retained")
    rows = ["| Trait context | Minimum | Median |", _separator(3)]
    for context in ("phenology", "life_history"):
        pair = [
            _numbers([counts.get(context + "_" + statistic)], context)[0]
            for statistic in ("minimum", "median")
        ]
        cells = (fixed(value, 4) for value in pair)
        rows.append("| " + " | ".join((context.replace("_", " "), *cells)) + " |")
    return "\n".join(rows)


def _inline_summary(
    key: str, name: str, item: JsonValue, biological: dict[str, JsonValue]
) -> str:
    """Inline token text: life-history summaries name each trait and arm."""
    if key not in LIFE_HISTORY_SUMMARIES or name not in ("mean", "mcse"):
        return _render(item)
    leaves = _leaves(item)
    names = _components(key, biological, len(leaves))
    if len(leaves) != len(names):
        raise TypeError("Ensemble components must match their summaries: " + key)
    entries = [
        f"{', '.join(part for part in (arm, trait) if part)} {_render(leaf)}"
        for (arm, trait), leaf in zip(names, leaves, strict=True)
    ]
    return (
        "; ".join(entries) if any(arm for arm, _ in names) else _sentence_list(entries)
    )


def ensemble_values(result: BiologicalSettingsResult) -> tuple[ManuscriptValue, ...]:
    config, responses = result.summary.get("config"), result.summary.get("responses")
    if not isinstance(config, dict) or not isinstance(responses, dict):
        raise TypeError("Biological ensemble configuration and responses required")
    values = [
        ManuscriptValue(
            "bioensemble.config." + key,
            _render(value),
            "biological_ensembles.json:config." + key,
        )
        for key, value in config.items()
    ]
    biological = result.summary.get("biological_config")
    if not isinstance(biological, dict):
        raise TypeError("Biological ensemble must retain the biological configuration")
    for key, value in responses.items():
        if not isinstance(value, dict):
            raise TypeError("Biological ensemble response summary must be an object")
        values.extend(
            ManuscriptValue(
                "bioensemble." + key + "." + name,
                _inline_summary(key, name, item, biological),
                "biological_ensembles.json:responses." + key + "." + name,
            )
            for name, item in value.items()
        )
    values.append(
        ManuscriptValue(
            "bioensemble.configuration",
            "| Quantity | Value |\n"
            + TABLE_SEPARATOR
            + "\n"
            + "\n".join(_rows(config)),
            "biological_ensembles.json:config",
        )
    )
    values.append(
        ManuscriptValue(
            "bioensemble.results",
            _ensemble_results(responses, biological),
            "biological_ensembles.json:responses",
        )
    )
    values.append(
        ManuscriptValue(
            "bioensemble.parent_counts",
            _parent_counts(responses),
            "biological_ensembles.json:responses.effective_parent_counts",
        )
    )
    return tuple(values)
