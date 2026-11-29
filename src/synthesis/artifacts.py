import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .analysis import StudyStatistics
from .dirichlet_model import LEARNING_RECORD
from .experiment import Experiment
from .experiment_reference import REFERENCE_RECORD
from .extensions import ExtensionStudy
from .population_validation import PopulationValidation
from .probability import FloatArray
from .report_tables import result_table
from .reproduction import BridgeStudy
from .visuals import plot_evolution, write_figures


def _array_json(value: FloatArray) -> float | list[float]:
    if value.ndim == 0:
        return float(value.item())
    return [float(value.item(i)) for i in range(value.size)]


def write_experiment(
    result: Experiment, output: Path, *, include_figures: bool = True
) -> str:
    output.mkdir(parents=True, exist_ok=True)
    arrays = {
        key: value
        for key, value in asdict(result).items()
        if key not in {"config", "checks", "reference"}
    }
    np.savez_compressed(output / "experiment.npz", **arrays)
    (output / "checks.json").write_text(
        json.dumps(dict(result.checks), indent=2, allow_nan=False) + "\n"
    )
    (output / REFERENCE_RECORD).write_text(
        json.dumps(result.reference, indent=2, allow_nan=False) + "\n"
    )
    (output / "study-config.json").write_text(
        result.config.model_dump_json(indent=2) + "\n"
    )
    if include_figures:
        _ = plot_evolution(result, output / "figures")
    table = result_table(result) + "\n"
    (output / "results.md").write_text(table)
    return table


def write_study(
    result: Experiment, extension: ExtensionStudy, stats: StudyStatistics, output: Path
) -> None:
    _ = write_experiment(result, output, include_figures=False)
    arrays = {
        key: value
        for key, value in asdict(extension).items()
        if key != "learning_model"
    }
    np.savez_compressed(output / "extensions.npz", **arrays)
    (output / LEARNING_RECORD).write_text(
        json.dumps(extension.learning_model, indent=2, allow_nan=False) + "\n"
    )
    (output / "statistics.json").write_text(
        json.dumps(asdict(stats), default=_array_json, indent=2, allow_nan=False) + "\n"
    )
    _ = write_figures(result, extension, stats, output / "figures")


def write_validation_arrays(
    bridge: BridgeStudy, validation: PopulationValidation, output: Path
) -> None:
    for study in (bridge, validation):
        for name, value in asdict(study).items():
            if not np.all(np.isfinite(value)):
                raise ValueError("Nonfinite validation artifact: " + name)
    np.savez_compressed(output / "bridges.npz", **asdict(bridge))
    np.savez_compressed(output / "population-validation.npz", **asdict(validation))
