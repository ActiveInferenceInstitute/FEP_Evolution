import json

import numpy as np
import pytest
from pydantic import ValidationError

from synthesis.study import DEFAULT_CONFIG, StudyConfig, load_study


def test_configuration_supplies_normalized_transmission():
    config = load_study()
    np.testing.assert_allclose(config.mutation_kernel().sum(axis=0), 1)
    np.testing.assert_array_equal(config.mutation_kernel(0), np.eye(3))


@pytest.mark.parametrize(
    "key,value",
    [
        ("seed", True),
        ("generations", 0),
        ("precision", -1),
        ("confidence", 1),
        ("initial_frequencies", [0.1, 0.1, 0.1]),
        ("reproduction", [[1, 0], [1, 1]]),
        ("mutation_grid", [0, 1.1]),
        ("population_grid", [1, 0]),
        ("planning_horizons", [5]),
        ("unknown", 7),
        ("exact_population_size", 0),
        ("exact_initial_counts", [1, 1, 1]),
        ("exact_initial_counts", [True, 2, 3]),
        ("exact_initial_counts", [-1, 3, 4]),
        ("exact_replicates", 63),
        ("belief_points", 1),
        ("bridge_tilt_points", 2),
        ("bridge_tilt_max", float("nan")),
    ],
)
def test_invalid_config_is_rejected(key, value):
    payload = json.loads(DEFAULT_CONFIG.read_text())
    payload[key] = value
    with pytest.raises(ValidationError):
        StudyConfig.model_validate_json(json.dumps(payload))
