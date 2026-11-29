import json

from pydantic import JsonValue, TypeAdapter

from .manuscript import ManuscriptValue
from .rg_study import RGStudyResult
from .synaptic_study import SynapticStudyResult


def _render(value: JsonValue) -> str:
    if isinstance(value, float):
        return f"{value:.8g}"
    if isinstance(value, str):
        return value.replace("|", r"\|").replace("\n", " ")
    if (
        isinstance(value, list)
        and value
        and all(isinstance(item, str) for item in value)
    ):
        return "; ".join(_render(item) for item in value)
    return json.dumps(value, allow_nan=False).replace("|", r"\|")


def _flatten(data: JsonValue, prefix: str = "") -> list[tuple[str, JsonValue]]:
    if isinstance(data, dict):
        return [
            item
            for key, value in data.items()
            for item in _flatten(value, prefix + "." + key if prefix else key)
        ]
    return [(prefix, data)]


def paper_values(
    rg: RGStudyResult,
    synaptic: SynapticStudyResult,
) -> tuple[ManuscriptValue, ...]:
    values: list[ManuscriptValue] = []
    adapter = TypeAdapter(JsonValue)
    for prefix, summary, filename in (
        ("rg", rg.summary, "renormalization.json"),
        ("synaptic", synaptic.summary, "synaptic-study.json"),
    ):
        rows = ["| Quantity | Computed value or method |", "|---|---|"]
        for key, value in _flatten(adapter.validate_python(summary)):
            values.append(
                ManuscriptValue(
                    prefix + "." + key, _render(value), filename + ":" + key
                )
            )
            if "sha256" not in key:
                rows.append(f"| {key.replace('_', ' ')} | {_render(value)} |")
        values.append(ManuscriptValue(prefix + ".results", "\n".join(rows), filename))
    # A summary without paired effects yields no rounded value; a template that
    # needs it then fails on the unknown token instead of printing a placeholder.
    effects = adapter.validate_python(synaptic.summary.get("paired_endpoint_effects"))
    if isinstance(effects, list) and effects:
        rounded = [f"{effect:.0f}" for effect in effects if isinstance(effect, float)]
        if len(rounded) != len(effects):
            raise TypeError("Paired synaptic endpoint effects must be numeric")
        values.append(
            ManuscriptValue(
                "synaptic.paired_endpoint_effects_rounded",
                ", ".join(rounded),
                "synaptic-study.json:paired_endpoint_effects",
            )
        )
    for name, summary in (
        ("synaptic", synaptic.summary),
        ("renormalization", rg.summary),
    ):
        data = adapter.validate_python(summary.get("config"))
        if not isinstance(data, dict):
            raise TypeError("Missing validated runtime configuration: " + name)
        rows = ["| Setting | Configured value |", "|---|---|"]
        for key, value in _flatten(data):
            values.append(
                ManuscriptValue(
                    "paper.config." + name + "." + key,
                    _render(value),
                    name + " study runtime configuration:" + key,
                )
            )
            rows.append(f"| {key.replace('_', ' ')} | {_render(value)} |")
        values.append(
            ManuscriptValue(
                "paper.configuration." + name,
                "\n".join(rows),
                "config/" + name + ".json",
            )
        )
    return tuple(values)
