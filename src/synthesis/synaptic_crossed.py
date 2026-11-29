"""Crossed contact-by-precision design scored on own sensors and a common target.

Contacts are either fixed or relocated, and precision is either fixed at its
prior mean or adapted by Gamma residual learning. The four arms share initial
contacts, training noise, held-out noise and relocation proposals within each
replicate, drawn in the same order as the paired study so that the fixed-contact
adapted-precision arm and the relocated adapted-precision arm reproduce that
study's fixed and adaptive arms exactly.

Every arm is scored two ways at each cycle. The own-sensor score is the held-out
conditional log density of the observations that arm's contacts produce. The
common target is the summed log posterior probability the arm's held-out filter
assigns to the true latent phase, which is defined by the wave and not by any
arm's sensors. Own-sensor scores compare different observation sets; target
scores compare decoders of one latent sequence.
"""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .gnn_runtime import condition_loglikelihood
from .manuscript import ManuscriptValue
from .probability import FloatArray, ProbabilityError
from .synaptic_config import (
    JSONValue,
    SynapticConfig,
    SynapticLayout,
    SynapticStudyResult,
    load_synaptic_layout,
)
from .synaptic_precision import PrecisionLayout, load_precision_layout
from .synaptic_study import Conditioner, _screen, cyclic_alignment, filter_sequence

__all__ = [
    "ARMS",
    "EFFECTS",
    "SynapticCrossedResult",
    "contrast_reading",
    "crossed_effects",
    "crossed_summary",
    "crossed_values",
    "run_synaptic_crossed",
    "save_synaptic_crossed",
    "true_phase",
]

ARMS: tuple[str, ...] = (
    "fixed_contacts_fixed_precision",
    "fixed_contacts_adapted_precision",
    "relocated_contacts_fixed_precision",
    "relocated_contacts_adapted_precision",
)
"""Arm index is 2 * relocated + adapted."""

EFFECTS: tuple[str, ...] = ("contacts", "precision", "interaction")
SCORES: tuple[str, ...] = ("heldout", "target")
_SCORE_LABEL = {"heldout": "own sensors", "target": "common target"}
_SOURCE = "synaptic-crossed.json"


SynapticCrossedResult = SynapticStudyResult


def true_phase(config: SynapticConfig) -> FloatArray:
    """Pool whose angle is nearest the wave position at each time sample.

    The wave position at sample t is 2 pi waves t / T and pool angles are
    2 pi k / pools, so the nearest pool is round(pools waves t / T) modulo pools.
    Exact half-way positions round up, using integer arithmetic.
    """
    t = config.time_samples
    index = np.arange(t)
    nearest = (2 * config.pools * config.waves * index + t) // (2 * t)
    return np.asarray(nearest % config.pools, dtype=np.float64)


def crossed_effects(scores: FloatArray) -> FloatArray:
    """Main effects and interaction per replicate from scores (arm, replicate).

    Contacts: mean over precision of relocated minus fixed. Precision: mean over
    contacts of adapted minus fixed. Interaction: the contact effect under adapted
    precision minus the contact effect under fixed precision.
    """
    if scores.ndim != 2 or scores.shape[0] != len(ARMS):
        raise ProbabilityError("crossed scores need axes (four arms, replicate)")
    fixed_fixed, fixed_adapted, moved_fixed, moved_adapted = scores
    return np.stack(
        [
            0.5 * (moved_fixed + moved_adapted - fixed_fixed - fixed_adapted),
            0.5 * (fixed_adapted + moved_adapted - fixed_fixed - moved_fixed),
            moved_adapted - moved_fixed - fixed_adapted + fixed_fixed,
        ]
    )


def _mean_se(values: FloatArray) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=1) / np.sqrt(values.size))


def _summarize(arrays: dict[str, FloatArray]) -> dict[str, JSONValue]:
    out: dict[str, JSONValue] = {}
    for score in SCORES:
        endpoint: FloatArray = arrays[f"{score}_logscore"][:, :, -1]
        effects = crossed_effects(endpoint)
        block: dict[str, JSONValue] = {}
        for name, values in zip(EFFECTS, effects, strict=True):
            mean, se = _mean_se(values)
            block[name] = {
                "mean": mean,
                "se": se,
                "per_replicate": [values.item(i) for i in range(values.size)],
            }
        arm_block: dict[str, JSONValue] = {}
        for arm, values in zip(ARMS, endpoint, strict=True):
            mean, se = _mean_se(values)
            arm_block[arm] = {"mean": mean, "se": se}
        out[score] = {"effects": block, "arms": arm_block}
    return out


def crossed_summary(
    config: SynapticConfig,
    arrays: dict[str, FloatArray],
    model_sha256: str,
    precision: tuple[PrecisionLayout, str],
) -> dict[str, JSONValue]:
    """Retained summary of the crossed design, recomputable from its archive."""
    return {
        "method": "crossed contact-by-precision design with own-sensor and common-target scores",
        "limitations": [
            "Own-sensor scores compare different observation sets and are not a common-data evidence ranking",
            "The target is the nearest pool to the wave position on a finite phase grid",
            "Target scores condition on filtering beliefs at frozen learned parameters",
            "Effects are paired contrasts over replicates in one synthetic setting",
        ],
        "config_sha256": sha256(config.model_dump_json().encode()).hexdigest(),
        "config": config.model_dump(mode="json"),
        "gnn_model_sha256": model_sha256,
        "precision_model": precision[0].ledger(precision[1]),
        "arms": list(ARMS),
        "effects": list(EFFECTS),
        "scores": {name: _SCORE_LABEL[name] for name in SCORES},
        "cycles": config.cycles,
        "replicates": config.replicates,
        **_summarize(arrays),
    }


def run_synaptic_crossed(
    config: SynapticConfig,
    *,
    authored: tuple[SynapticLayout, str] | None = None,
    condition: Conditioner = condition_loglikelihood,
    learning: tuple[PrecisionLayout, str] | None = None,
) -> SynapticCrossedResult:
    """Run the four-arm crossed design and score every arm on both targets.

    Gamma hyperparameters and the screen come from the authored precision model.
    """
    n, r, c, t = (
        config.pools * config.contacts_per_pool,
        config.replicates,
        config.cycles,
        config.time_samples,
    )
    layout, model_sha = load_synaptic_layout() if authored is None else authored
    gamma = load_precision_layout() if learning is None else learning
    gamma[0].check_config(config)
    expected: FloatArray = np.asarray(layout.expected_contacts, dtype=np.float64)
    angles: FloatArray = np.asarray(layout.phase_angles, dtype=np.float64)
    activity: FloatArray = np.exp(
        config.bump_concentration
        * (np.cos(2 * np.pi * config.waves * np.arange(t)[:, None] / t - angles) - 1)
    )
    phase_means: FloatArray = np.exp(
        config.bump_concentration * (np.cos(angles[:, None] - angles) - 1)
    )
    means: FloatArray = phase_means[:, expected.astype(int)]
    advance = config.waves * config.pools / t
    transition: FloatArray = (1 - advance) * np.eye(config.pools) + advance * np.roll(
        np.eye(config.pools), 1, axis=0
    )
    prior: FloatArray = np.asarray(layout.D, dtype=np.float64)
    truth: FloatArray = true_phase(config)
    truth_index = truth.astype(int)
    steps = np.arange(t)
    arms = len(ARMS)
    moves = np.array([False, False, True, True])
    adapts = np.array([False, True, False, True])
    fixed_precision = np.full(n, gamma[0].shape / gamma[0].rate)
    arrays: dict[str, FloatArray] = {
        key: np.empty((arms, r, c, n))
        for key in (
            "assignments",
            "log_precision",
            "screening_probability",
            "relocation_mask",
        )
    }
    arrays.update(
        {
            key: np.empty((arms, r, c))
            for key in (
                "training_logscore",
                "heldout_logscore",
                "target_logscore",
                "relocated_counts",
                "cyclic_alignment",
            )
        }
    )
    arrays.update(
        expected_contacts=expected,
        true_phase=truth,
        relocation_proposals=np.empty((r, c, n)),
    )
    for replicate in range(r):
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, replicate]))
        initial = rng.permutation(expected).astype(int)
        contacts = np.stack([initial.copy() for _ in range(arms)])
        shape: FloatArray = np.full((arms, n), gamma[0].shape)
        rate: FloatArray = np.full((arms, n), gamma[0].rate)
        for cycle in range(c):
            training_noise = rng.normal(0, config.observation_sd, (t, n))
            heldout_noise = rng.normal(0, config.observation_sd, (t, n))
            proposals = rng.integers(0, config.pools, n)
            arrays["relocation_proposals"][replicate, cycle] = proposals
            _ = rng.permutation(t)  # keeps streams aligned with the paired study
            for arm in range(arms):
                adapted = bool(adapts[arm])
                observed: FloatArray = activity[:, contacts[arm]] + training_noise
                heldout: FloatArray = activity[:, contacts[arm]] + heldout_noise
                training_precision: FloatArray = (
                    np.asarray(shape[arm] / rate[arm], dtype=np.float64)
                    if adapted
                    else fixed_precision
                )
                training = filter_sequence(
                    observed, means, training_precision, transition, prior, condition
                )
                precision = training_precision
                if adapted:
                    shape[arm] += t / 2
                    rate[arm] += 0.5 * training.expected_squared_residual
                    precision = np.asarray(shape[arm] / rate[arm], dtype=np.float64)
                screening = _screen(
                    training.expected_squared_residual, t, gamma, condition
                )
                evaluation = filter_sequence(
                    heldout, means, precision, transition, prior, condition
                )
                picked: FloatArray = np.asarray(
                    evaluation.beliefs[steps, truth_index], dtype=np.float64
                )
                if np.any(picked <= 0):
                    raise ProbabilityError("held-out posterior excluded the true phase")
                relocate = (
                    (screening < config.screening_threshold)
                    & bool(moves[arm])
                    & (cycle < c - 1)
                )
                arrays["relocation_mask"][arm, replicate, cycle] = relocate
                arrays["assignments"][arm, replicate, cycle] = contacts[arm]
                arrays["log_precision"][arm, replicate, cycle] = np.log(precision)
                arrays["screening_probability"][arm, replicate, cycle] = screening
                arrays["training_logscore"][arm, replicate, cycle] = training.logscore
                arrays["heldout_logscore"][arm, replicate, cycle] = evaluation.logscore
                arrays["target_logscore"][arm, replicate, cycle] = float(
                    np.sum(np.log(picked))
                )
                arrays["relocated_counts"][arm, replicate, cycle] = np.count_nonzero(
                    relocate
                )
                arrays["cyclic_alignment"][arm, replicate, cycle] = cyclic_alignment(
                    np.asarray(contacts[arm], dtype=np.float64), expected
                )
                contacts[arm, relocate] = proposals[relocate]
                if adapted:
                    shape[arm, relocate], rate[arm, relocate] = (
                        gamma[0].shape,
                        gamma[0].rate,
                    )
    summary = crossed_summary(config, arrays, model_sha, gamma)
    for value in arrays.values():
        if not np.all(np.isfinite(value)):
            raise ProbabilityError("crossed synaptic study produced nonfinite output")
        value.setflags(write=False)
    return SynapticStudyResult(arrays, summary)


def save_synaptic_crossed(result: SynapticCrossedResult, output: Path) -> None:
    """Write the retained arrays and summary beside the paired study artifacts."""
    np.savez_compressed(
        output / "synaptic-crossed.npz", allow_pickle=False, **result.arrays
    )
    _ = (output / _SOURCE).write_text(
        json.dumps(result.summary, indent=2, allow_nan=False) + "\n"
    )


def _block(summary: dict[str, JSONValue], *path: str) -> dict[str, JSONValue]:
    node: JSONValue = summary
    for key in path:
        if not isinstance(node, dict) or key not in node:
            raise ProbabilityError("crossed summary lacks " + ".".join(path))
        node = node[key]
    if not isinstance(node, dict):
        raise ProbabilityError("crossed summary entry is not a mapping")
    return node


def _number(block: dict[str, JSONValue], key: str) -> float:
    value = block.get(key)
    if not isinstance(value, float):
        raise ProbabilityError("crossed summary entry is not numeric: " + key)
    return value


_SUPPORT = 2.0
"""Standard errors by which an effect must clear zero before prose calls it a gain or loss."""


def contrast_reading(summary: dict[str, JSONValue]) -> str:
    """Sentence fragment stating the own-sensor against common-target contrast.

    The fragment is supported only when relocation and adaptation each raise the
    own-sensor score and lower the common-target score by more than the configured
    number of standard errors. Any other sign pattern or a smaller effect raises, so
    the manuscript cannot keep a sentence the configured run no longer supports.
    """
    for name in ("contacts", "precision"):
        own = _block(summary, "heldout", "effects", name)
        target = _block(summary, "target", "effects", name)
        gain = _number(own, "mean") - _SUPPORT * _number(own, "se")
        loss = _number(target, "mean") + _SUPPORT * _number(target, "se")
        if gain <= 0 or loss >= 0:
            raise ProbabilityError(
                f"the {name} contrast is not an own-sensor gain with a "
                "common-target loss in this run"
            )
    return (
        "the gains in own-sensor prediction from relocation and adaptation "
        "coincide with losses on the common target"
    )


def crossed_values(result: SynapticCrossedResult) -> tuple[ManuscriptValue, ...]:
    """Registry values: per-effect means and standard errors plus the results table."""
    values: list[ManuscriptValue] = []
    rows = [
        "| Quantity | Own sensors | Common target |",
        "|:--------------------------------|-------------:|-------------:|",
    ]
    cells: dict[str, dict[str, str]] = {}
    for score in SCORES:
        for name in ARMS:
            arm = _block(result.summary, score, "arms", name)
            mean, se = _number(arm, "mean"), _number(arm, "se")
            key = f"crossed.{score}.arm.{name}"
            values.append(ManuscriptValue(key + ".mean", f"{mean:.5g}", _SOURCE))
            values.append(ManuscriptValue(key + ".se", f"{se:.5g}", _SOURCE))
            cells.setdefault(name, {})[score] = f"{mean:.1f} ({se:.1f})"
        for name in EFFECTS:
            effect = _block(result.summary, score, "effects", name)
            mean, se = _number(effect, "mean"), _number(effect, "se")
            key = f"crossed.{score}.effect.{name}"
            values.append(ManuscriptValue(key + ".mean", f"{mean:.5g}", _SOURCE))
            values.append(ManuscriptValue(key + ".se", f"{se:.5g}", _SOURCE))
            cells.setdefault("effect_" + name, {})[score] = f"{mean:.1f} ({se:.1f})"
    labels = {
        **{name: name.replace("_", " ") for name in ARMS},
        "effect_contacts": "main effect of relocation",
        "effect_precision": "main effect of adaptation",
        "effect_interaction": "interaction",
    }
    for key, label in labels.items():
        rows.append(f"| {label} | {cells[key]['heldout']} | {cells[key]['target']} |")
    values.extend(
        ManuscriptValue("crossed." + key, str(len(collection)), source)
        for key, collection, source in (
            ("arms", ARMS, "src/synthesis/synaptic_crossed.py:ARMS"),
            ("contrasts", EFFECTS, "src/synthesis/synaptic_crossed.py:EFFECTS"),
            ("scores", SCORES, "src/synthesis/synaptic_crossed.py:SCORES"),
        )
    )
    values.append(ManuscriptValue("crossed.table", "\n".join(rows), _SOURCE))
    values.append(
        ManuscriptValue("crossed.reading", contrast_reading(result.summary), _SOURCE)
    )
    return tuple(values)
