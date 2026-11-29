"""Execute and retain the finite numerical study families in one native epoch."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from .active_inference import CategoricalModel
from .analysis import StudyStatistics, analyze_experiment
from .artifacts import write_study, write_validation_arrays
from .biological_ensemble_figures import write_ensemble_figures
from .biological_ensembles import (
    load_ensemble_config,
    run_biological_ensembles,
    save_biological_ensembles,
)
from .biological_figures import write_biological_figures
from .biological_settings import (
    BiologicalSettingsResult,
    load_biological_settings,
    run_biological_settings,
    save_biological_settings,
)
from .concordance_abstracts import write_concordance_abstracts
from .ecosystem import run_ecosystem
from .ecosystem_config import load_ecosystem_config
from .ecosystem_export import export_ecosystem
from .ecosystem_figures import write_ecosystem_figures
from .ecosystem_types import EcosystemResult
from .experiment import Experiment, run_experiment
from .extensions import ExtensionStudy, run_extensions
from .foraging_figure import write_foraging_figure
from .foraging_report import ForagingStudy, run_foraging_study, save_foraging_study
from .gnn_runtime import ModelExecution, RuntimeReceipt, reset_session, runtime_receipt
from .narrative_figures import write_narrative_figures
from .operator_figure import write_operator_figure
from .operator_witness import OperatorWitness, run_operator_witness
from .paper_figures import plot_multiscale_structure, plot_synaptic_study
from .population_validation import PopulationValidation, run_population_validation
from .reproduction import BridgeStudy, run_bridge_study
from .rg_figures import plot_rg_study
from .rg_memory_design import load_rg_memory_config
from .rg_memory_export import export_rg_memory
from .rg_memory_figures import write_rg_memory_figures
from .rg_memory_study import run_rg_memory_study
from .rg_memory_types import RGMemoryResult
from .rg_study import RGStudyResult, load_rg_config, run_rg_study
from .source_lineage import ROOT, execution_delta, source_hashes
from .switching import run_switching
from .switching_config import load_switching_config
from .switching_export import export_switching
from .switching_figures import write_switching_figures
from .switching_types import SwitchingResult
from .synaptic_config import load_synaptic_config
from .synaptic_crossed import run_synaptic_crossed, save_synaptic_crossed
from .synaptic_study import SynapticStudyResult, run_synaptic_study
from .systems_graphical_abstract import write_systems_graphical_abstract
from .validation_figures import write_validation_figures


@dataclass(frozen=True, slots=True)
class NumericProducts:
    """Study results reused by reporting and native production acceptance."""

    experiment: Experiment
    extension: ExtensionStudy
    statistics: StudyStatistics
    bridge: BridgeStudy
    validation: PopulationValidation
    biological: BiologicalSettingsResult
    ensembles: BiologicalSettingsResult
    rg: RGStudyResult
    synaptic: SynapticStudyResult
    ecosystem: EcosystemResult
    switching: SwitchingResult
    operator: OperatorWitness
    production: RuntimeReceipt
    families: tuple[tuple[str, tuple[ModelExecution, ...]], ...]
    rg_memory: RGMemoryResult
    synaptic_crossed: SynapticStudyResult
    foraging: ForagingStudy


def run_numeric_products(
    model: CategoricalModel, output: Path, gnn_root: Path
) -> NumericProducts:
    """Preserve each production family's actual native-operation boundary."""
    reset_session(gnn_root)
    experiment = run_experiment(model)
    baseline_epoch = runtime_receipt()
    for name, value in experiment.checks:
        if "error" in name and value > 1e-12:
            raise RuntimeError(f"Numerical identity failed: {name}={value}")
    if not all(
        np.all(np.isfinite(a))
        for a in (
            experiment.growth,
            experiment.selected,
            experiment.mutated,
            experiment.drift,
        )
    ):
        raise RuntimeError("Nonfinite experiment output")
    extension = run_extensions(model, experiment)
    extension_epoch = runtime_receipt()
    statistics = analyze_experiment(experiment)
    write_study(experiment, extension, statistics, output)
    bridge = run_bridge_study(model, experiment.config)
    bridge_epoch = runtime_receipt()
    validation = run_population_validation(
        experiment.growth, experiment.preference_only_growth, experiment.config
    )
    write_validation_arrays(bridge, validation, output)
    _ = write_validation_figures(
        bridge, validation, experiment.config, output / "figures"
    )
    biological_config = load_biological_settings(
        ROOT / "config/biological_settings.json"
    )
    biological = run_biological_settings(biological_config)
    ensembles = run_biological_ensembles(
        biological_config,
        load_ensemble_config(ROOT / "config/biological_ensembles.json"),
    )
    biological_epoch = runtime_receipt()
    _ = save_biological_settings(biological, output)
    _ = write_biological_figures(biological, output / "figures")
    _ = write_systems_graphical_abstract(output / "figures")
    _ = write_concordance_abstracts(output / "figures")
    _ = write_narrative_figures(output / "figures")
    save_biological_ensembles(ensembles, output)
    _ = write_ensemble_figures(ensembles, output / "figures")
    rg_config = load_rg_config(ROOT / "config/renormalization.json")
    rg = run_rg_study(rg_config)
    rg_memory = run_rg_memory_study(
        rg_config, load_rg_memory_config(ROOT / "config/rg_memory.json")
    )
    _ = export_rg_memory(rg_memory, output / "rg-memory", local_sources=source_hashes())
    _ = write_rg_memory_figures(rg_memory, output / "figures")
    synaptic_config = load_synaptic_config(ROOT / "config/synaptic.json")
    synaptic = run_synaptic_study(synaptic_config)
    synaptic_crossed = run_synaptic_crossed(synaptic_config)
    save_synaptic_crossed(synaptic_crossed, output)
    synaptic_epoch = runtime_receipt()
    foraging = run_foraging_study(ROOT)
    save_foraging_study(foraging, output)
    _ = write_foraging_figure(output / "figures", foraging)
    ecosystem = run_ecosystem(
        load_ecosystem_config(ROOT / "config/ecosystem.json"),
        gnn_root=gnn_root,
        model_path=ROOT / "models/ecosystem_agent.md",
    )
    ecosystem_epoch = runtime_receipt()
    switching = run_switching(
        load_switching_config(ROOT / "config/switching.json"),
        gnn_root=gnn_root,
        model_path=ROOT / "models/phenotypic_switching.md",
    )
    production_epoch = runtime_receipt()
    _ = export_switching(switching, output / "switching", local_sources=source_hashes())
    _ = write_switching_figures(switching, output / "figures")
    _ = export_ecosystem(ecosystem, output / "ecosystem", local_sources=source_hashes())
    _ = write_ecosystem_figures(ecosystem, output / "figures")
    operator = run_operator_witness(model)
    np.savez_compressed(
        output / "operator-witness.npz", allow_pickle=False, **dict(operator.arrays)
    )
    _ = (output / "operator-witness.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "study": "finite_operator_classical_boundary",
                "model_sha256": sha256(
                    (ROOT / "models/evolution_agent.md").read_bytes()
                ).hexdigest(),
                "checks": dict(operator.checks),
                "arrays_sha256": sha256(
                    (output / "operator-witness.npz").read_bytes()
                ).hexdigest(),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    _ = write_operator_figure(operator, output / "figures")
    families = {
        "baseline": execution_delta(None, baseline_epoch),
        "extensions": execution_delta(baseline_epoch, extension_epoch),
        "bridges": execution_delta(extension_epoch, bridge_epoch),
        "biology": execution_delta(bridge_epoch, biological_epoch),
        "synaptic": execution_delta(biological_epoch, synaptic_epoch),
        "ecosystem": execution_delta(synaptic_epoch, ecosystem_epoch),
        "switching": execution_delta(ecosystem_epoch, production_epoch),
    }
    for name, study in (("renormalization", rg), ("synaptic-study", synaptic)):
        np.savez_compressed(output / f"{name}.npz", allow_pickle=False, **study.arrays)
        _ = (output / f"{name}.json").write_text(
            json.dumps(study.summary, indent=2, allow_nan=False) + "\n"
        )
    _ = plot_rg_study(rg, output / "figures")
    _ = plot_synaptic_study(synaptic, output / "figures")
    _ = plot_multiscale_structure(output / "figures")
    return NumericProducts(
        experiment,
        extension,
        statistics,
        bridge,
        validation,
        biological,
        ensembles,
        rg,
        synaptic,
        ecosystem,
        switching,
        operator,
        production_epoch,
        tuple(families.items()),
        rg_memory,
        synaptic_crossed,
        foraging,
    )
