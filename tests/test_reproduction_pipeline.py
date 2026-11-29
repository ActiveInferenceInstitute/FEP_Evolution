import numpy as np

from scripts.reproduce import execution_delta
from src.synthesis.active_inference import CategoricalModel
from src.synthesis.gnn_runtime import (
    action_values,
    infer,
    reset_session,
    runtime_receipt,
)


def test_production_delta_attributes_real_calls_and_reset_epoch():
    model = CategoricalModel(
        np.array([[0.8, 0.2], [0.2, 0.8]]),
        np.array([[0.9, 0.1], [0.1, 0.9]])[:, :, None],
        np.array([0.4, 0.6]),
        np.array([0.5, 0.5]),
    )
    reset_session()
    infer(model, 0, model.D)
    before = runtime_receipt()
    infer(model, 1, model.D)
    action_values(model, model.D)
    delta = execution_delta(before, runtime_receipt())
    assert len(delta) == 1
    assert delta[0].posterior_calls == 1
    assert delta[0].action_score_calls == 2
    reset_session()
    infer(model, 0, model.D)
    fresh = execution_delta(None, runtime_receipt())
    assert len(fresh) == 1
    assert fresh[0].posterior_calls == 1
    assert fresh[0].action_score_calls == 0
