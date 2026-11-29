import numpy as np
import pytest

from synthesis.manuscript import ManuscriptRegistry
from synthesis.paper_report import paper_values
from synthesis.rg_study import RGConfig, run_rg_study
from synthesis.synaptic_config import SynapticConfig
from synthesis.synaptic_study import run_synaptic_study


def test_report_numbers_are_derived_from_actual_arrays_and_retained_summaries():
    rg = run_rg_study(RGConfig())
    study = run_synaptic_study(SynapticConfig(cycles=2, time_samples=15, replicates=2))
    values = paper_values(rg, study)
    registry = ManuscriptRegistry(values)
    rendered, uses = registry.render(
        "{{rg.moran_max_prediction_tv}} {{synaptic.paired_endpoint_effect}}",
        "test-report",
    )
    actual = [float(x) for x in rendered.split()]
    effects = (
        study.arrays["heldout_logscore"][0, :, -1]
        - study.arrays["heldout_logscore"][1, :, -1]
    )
    assert actual == pytest.approx([np.max(rg.arrays["moran_error"]), np.mean(effects)])
    assert all(value.source for value in values)
    lookup = {value.key: value.rendered for value in values}
    assert lookup["paper.config.synaptic.time_samples"] == "15"
    assert lookup["paper.config.synaptic.cycles"] == "2"
    assert lookup["paper.config.synaptic.replicates"] == "2"
    assert len(uses) == 2
    assert all(not value.key.startswith("spm.") for value in values)
