"""Acceptance replay of the paired and crossed synaptic studies.

The retained archives hold the outputs of native GNN conditioning. Acceptance admits
them strictly, regenerates every quantity that is a deterministic function of the
configuration and the authored model (seeded streams, wave activity, relocation
logic, Gamma bookkeeping bounds, alignment, true phase, snapshot observations),
recomputes both summaries from the retained arrays with the functions that wrote
them, and requires the two archives to agree where the crossed design promises to
reproduce the paired one. It then reruns both studies from the committed
configuration and the authored model through the pinned native runner, which
`gnn_runtime.admitted_root` admits at the configured revision, and compares every
retained array with the rerun. Decisions (contacts, relocation masks, counts,
proposals, the true phase) must match exactly. Conditional log scores, screening
probabilities, precisions, beliefs and the shuffled-endpoint control match to
`REPLAY_REL` and `REPLAY_ABS`. The native runner is deterministic: repeated
posterior calls return identical bytes, and the production archives reproduce
bit for bit on the platform that wrote them. The tolerance admits the closed-form
reference conditioner, which agrees with the runner to 1.1e-13 relative and 1.8e-12
absolute on the committed design, and floating-point differences between
platforms. An archive whose scores were edited and whose summary was recomputed and
rehashed therefore fails the rerun. The rerun conditions every filtering and
screening step once, so it reproduces the native posterior-call count that the
production receipt binds, which the acceptance checks against the design as well.
"""

import json
import math
from collections.abc import Mapping
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Final, cast
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile

from .gnn_runtime import admitted_root, condition_loglikelihood
from .model_audit_receipt import SystemsReceipt, check_bound_artifact
from .probability import FloatArray
from .source_lineage import ROOT
from .synaptic_config import (
    JSONValue,
    SynapticConfig,
    SynapticLayout,
    load_synaptic_config,
    parse_authored_layout,
)
from .synaptic_crossed import ARMS, crossed_summary, run_synaptic_crossed, true_phase
from .synaptic_precision import PRECISION_MODEL, PrecisionLayout, parse_precision_source
from .synaptic_study import (
    Conditioner,
    cyclic_alignment,
    paired_summary,
    run_synaptic_study,
)

__all__ = [
    "REPLAY_ABS",
    "REPLAY_REL",
    "check_replayed",
    "check_synaptic",
    "expected_posterior_calls",
    "summaries_agree",
]

REL: Final = 1e-12
ABS: Final = 1e-12
REPLAY_REL: Final = 1e-10
REPLAY_ABS: Final = 1e-10
"""Tolerance of the native rerun: three orders above the measured closed-form gap."""
DISCRETE: Final = frozenset(
    {
        "assignments",
        "relocation_mask",
        "relocated_counts",
        "relocation_proposals",
        "expected_contacts",
        "true_phase",
    }
)
"""Arrays that carry decisions or labels and must replay exactly."""
MODEL: Final = "models/synaptic_sequence.md"
PRECISION: Final = f"models/{PRECISION_MODEL}"
CONFIG: Final = "config/synaptic.json"
PAIRED: Final = "synaptic-study"
CROSSED: Final = "synaptic-crossed"

Shapes = dict[str, tuple[int, ...]]
Arrays = dict[str, FloatArray]


def _fail(what: str) -> RuntimeError:
    return RuntimeError(f"Synaptic replay rejected the retained evidence: {what}")


def summaries_agree(
    expected: JSONValue, claimed: object, rel: float = REL, absolute: float = ABS
) -> bool:
    """Exact structure and strings; floats to the replay tolerance; ints exact."""
    if isinstance(expected, bool) or isinstance(claimed, bool):
        return type(expected) is type(claimed) and expected == claimed
    if isinstance(expected, dict):
        if not isinstance(claimed, dict):
            return False
        mapping = cast(Mapping[object, object], claimed)
        if set(mapping) != set(expected):
            return False
        return all(
            summaries_agree(expected[key], mapping[key], rel, absolute)
            for key in expected
        )
    if isinstance(expected, list):
        if not isinstance(claimed, list):
            return False
        items = cast(list[object], claimed)
        return len(items) == len(expected) and all(
            summaries_agree(a, b, rel, absolute)
            for a, b in zip(expected, items, strict=True)
        )
    if isinstance(expected, float):
        return (
            isinstance(claimed, float | int)
            and math.isfinite(claimed)
            and math.isclose(expected, claimed, rel_tol=rel, abs_tol=absolute)
        )
    return type(expected) is type(claimed) and expected == claimed


def _shapes(config: SynapticConfig, arms: int, crossed: bool) -> Shapes:
    n = config.pools * config.contacts_per_pool
    r, c, t = config.replicates, config.cycles, config.time_samples
    shapes: Shapes = {
        "assignments": (arms, r, c, n),
        "log_precision": (arms, r, c, n),
        "screening_probability": (arms, r, c, n),
        "relocation_mask": (arms, r, c, n),
        "training_logscore": (arms, r, c),
        "heldout_logscore": (arms, r, c),
        "relocated_counts": (arms, r, c),
        "cyclic_alignment": (arms, r, c),
        "expected_contacts": (n,),
        "relocation_proposals": (r, c, n),
    }
    if crossed:
        shapes["target_logscore"] = (arms, r, c)
        shapes["true_phase"] = (t,)
        return shapes
    shapes.update(
        phase_activity=(t, config.pools),
        shuffled_endpoint_logscore=(arms, r),
        first_observations=(t, n),
        final_observations=(t, n),
        first_beliefs=(t, config.pools),
        final_beliefs=(t, config.pools),
    )
    return shapes


def _admit(output: Path, relative: str, shapes: Shapes) -> Arrays:
    """Load an archive whose roster, dtype, shapes and values are all as declared."""
    arrays: Arrays = {}
    try:
        with cast(NpzFile, np.load(output / relative, allow_pickle=False)) as archive:
            if set(cast(list[str], archive.files)) != set(shapes):
                raise _fail(f"{relative} roster differs from the study design")
            for name, shape in shapes.items():
                value = cast(FloatArray, archive[name])
                if (
                    value.dtype != np.float64
                    or value.shape != shape
                    or not np.all(np.isfinite(value))
                ):
                    raise _fail(f"{relative} array {name} is malformed")
                arrays[name] = value
    except (OSError, ValueError, BadZipFile) as error:
        raise _fail(f"{relative} cannot be read") from error
    return arrays


def _summary(output: Path, relative: str) -> dict[str, JSONValue]:
    try:
        document = cast(object, json.loads((output / relative).read_bytes()))
    except (OSError, ValueError) as error:
        raise _fail(f"{relative} cannot be read") from error
    if not isinstance(document, dict):
        raise _fail(f"{relative} is not a mapping")
    return cast(dict[str, JSONValue], document)


def _wave(config: SynapticConfig, layout: SynapticLayout) -> FloatArray:
    angles: FloatArray = np.asarray(layout.phase_angles, dtype=np.float64)
    steps: FloatArray = np.arange(config.time_samples, dtype=np.float64)
    return np.asarray(
        np.exp(
            config.bump_concentration
            * (
                np.cos(
                    2 * np.pi * config.waves * steps[:, None] / config.time_samples
                    - angles
                )
                - 1
            )
        ),
        dtype=np.float64,
    )


class _Streams:
    """The seeded draws that every arm of a replicate shares."""

    initial: FloatArray
    proposals: FloatArray
    first_noise: FloatArray
    final_noise: FloatArray

    def __init__(self, config: SynapticConfig, expected: FloatArray) -> None:
        n = expected.size
        r, c, t = config.replicates, config.cycles, config.time_samples
        self.initial = np.empty((r, n))
        self.proposals = np.empty((r, c, n))
        self.first_noise = np.empty((t, n))
        self.final_noise = np.empty((t, n))
        for replicate in range(r):
            rng = np.random.default_rng(
                np.random.SeedSequence([config.seed, replicate])
            )
            self.initial[replicate] = rng.permutation(expected)
            for cycle in range(c):
                training = rng.normal(0, config.observation_sd, (t, n))
                _ = rng.normal(0, config.observation_sd, (t, n))
                self.proposals[replicate, cycle] = rng.integers(0, config.pools, n)
                _ = rng.permutation(t)
                if replicate == 0 and cycle == 0:
                    self.first_noise = training
                if replicate == 0 and cycle == c - 1:
                    self.final_noise = training


def _check_dynamics(
    arrays: Arrays,
    config: SynapticConfig,
    gamma: PrecisionLayout,
    streams: _Streams,
    moves: tuple[bool, ...],
    adapts: tuple[bool, ...],
    label: str,
) -> None:
    """Relocation, bookkeeping and alignment follow from the retained decisions."""
    arms = len(moves)
    r, c, t = config.replicates, config.cycles, config.time_samples
    assignments = arrays["assignments"]
    mask = arrays["relocation_mask"]
    screening = arrays["screening_probability"]
    expected = arrays["expected_contacts"]
    fixed = math.log(gamma.shape / gamma.rate)
    if (
        np.any(np.abs(assignments - np.round(assignments)) > 0)
        or np.any(assignments < 0)
        or np.any(assignments >= config.pools)
        or np.any((mask != 0) & (mask != 1))
        or np.any(screening < 0)
        or np.any(screening > 1)
    ):
        raise _fail(f"{label} contacts, masks or screening probabilities are invalid")
    if not np.array_equal(arrays["relocation_proposals"], streams.proposals):
        raise _fail(f"{label} relocation proposals differ from the seeded stream")
    for arm in range(arms):
        for replicate in range(r):
            if not np.array_equal(
                assignments[arm, replicate, 0], streams.initial[replicate]
            ):
                raise _fail(f"{label} arms do not start from the seeded layout")
            age = np.zeros(expected.size)
            for cycle in range(c):
                relocate = (
                    (screening[arm, replicate, cycle] < config.screening_threshold)
                    & moves[arm]
                    & (cycle < c - 1)
                )
                if not np.array_equal(mask[arm, replicate, cycle] != 0, relocate):
                    raise _fail(f"{label} relocation does not follow screening")
                if int(np.count_nonzero(relocate)) != int(
                    arrays["relocated_counts"][arm, replicate, cycle]
                ):
                    raise _fail(f"{label} relocation counts differ from the masks")
                if not math.isclose(
                    cyclic_alignment(assignments[arm, replicate, cycle], expected),
                    float(arrays["cyclic_alignment"][arm, replicate, cycle]),
                    rel_tol=REL,
                    abs_tol=ABS,
                ):
                    raise _fail(f"{label} cyclic alignment is not that of the contacts")
                precision = np.exp(arrays["log_precision"][arm, replicate, cycle])
                if adapts[arm]:
                    bound = (gamma.shape + (age + 1) * t / 2) / gamma.rate
                    if np.any(precision > bound * (1 + 1e-9)):
                        raise _fail(f"{label} precision exceeds its Gamma bookkeeping")
                elif np.any(
                    np.abs(arrays["log_precision"][arm, replicate, cycle] - fixed) > ABS
                ):
                    raise _fail(f"{label} fixed precision is not the prior mean")
                if cycle < c - 1:
                    following = np.where(
                        relocate,
                        streams.proposals[replicate, cycle],
                        assignments[arm, replicate, cycle],
                    )
                    if not np.array_equal(
                        following, assignments[arm, replicate, cycle + 1]
                    ):
                        raise _fail(f"{label} contacts do not follow relocation")
                    age = np.where(relocate, 0.0, age + 1)


def _check_paired(
    arrays: Arrays,
    config: SynapticConfig,
    layout: SynapticLayout,
    precision: PrecisionLayout,
    streams: _Streams,
) -> None:
    expected: FloatArray = np.asarray(layout.expected_contacts, dtype=np.float64)
    activity = _wave(config, layout)
    if not np.array_equal(arrays["expected_contacts"], expected) or not np.allclose(
        arrays["phase_activity"], activity, rtol=0, atol=ABS
    ):
        raise _fail("paired layout or wave activity differs from the authored model")
    _check_dynamics(
        arrays, config, precision, streams, (True, False), (True, True), "paired"
    )
    for label, noise, replicate_cycle in (
        ("first", streams.first_noise, 0),
        ("final", streams.final_noise, config.cycles - 1),
    ):
        contacts = arrays["assignments"][0, 0, replicate_cycle].astype(np.int64)
        observed = activity[:, contacts] + noise
        if not np.allclose(arrays[f"{label}_observations"], observed, rtol=0, atol=ABS):
            raise _fail(f"paired {label} snapshot observations are not regenerated")
        beliefs = arrays[f"{label}_beliefs"]
        if np.any(beliefs < 0) or not np.allclose(
            np.sum(beliefs, axis=1), 1.0, rtol=0, atol=1e-9
        ):
            raise _fail(f"paired {label} snapshot beliefs are not distributions")


def _check_crossed(
    arrays: Arrays,
    config: SynapticConfig,
    layout: SynapticLayout,
    precision: PrecisionLayout,
    streams: _Streams,
) -> None:
    expected: FloatArray = np.asarray(layout.expected_contacts, dtype=np.float64)
    if not np.array_equal(arrays["expected_contacts"], expected) or not np.array_equal(
        arrays["true_phase"], true_phase(config)
    ):
        raise _fail("crossed layout or true phase differs from the design")
    if np.any(arrays["target_logscore"] > 0):
        raise _fail("crossed target score exceeds zero log probability")
    _check_dynamics(
        arrays,
        config,
        precision,
        streams,
        (False, False, True, True),
        (False, True, False, True),
        "crossed",
    )


_SHARED: Final = (
    "assignments",
    "log_precision",
    "screening_probability",
    "relocation_mask",
    "training_logscore",
    "heldout_logscore",
    "relocated_counts",
    "cyclic_alignment",
)


def _check_reproduction(paired: Arrays, crossed: Arrays) -> None:
    """The crossed design promises to reproduce the paired arms it contains."""
    for source, target in ((0, 3), (1, 1)):
        for name in _SHARED:
            if not np.allclose(
                paired[name][source], crossed[name][target], rtol=1e-9, atol=1e-9
            ):
                raise _fail(
                    f"crossed arm {ARMS[target]} does not reproduce the paired {name}"
                )
    for name in ("expected_contacts", "relocation_proposals"):
        if not np.array_equal(paired[name], crossed[name]):
            raise _fail(f"paired and crossed {name} differ")


def _digest(receipt: SystemsReceipt, relative: str, root: Path) -> str:
    bound = receipt.local_sources.get(relative)
    if bound is None or sha256((root / relative).read_bytes()).hexdigest() != bound:
        raise _fail(f"{relative} differs from the receipt's source epoch")
    return bound


def expected_posterior_calls(config: SynapticConfig) -> int:
    n = config.pools * config.contacts_per_pool
    r, c, t = config.replicates, config.cycles, config.time_samples
    cycle_calls = 2 * t + n
    return r * c * (2 + 4) * cycle_calls + 2 * r * t


def _check_calls(receipt: SystemsReceipt, config: SynapticConfig) -> None:
    """Every conditioning step of both studies is one native posterior call."""
    family = receipt.production_families.get("synaptic")
    if family is None:
        raise _fail("the production receipt lacks the synaptic family")
    if (
        sum(model.posterior_calls for model in family)
        != expected_posterior_calls(config)
        or sum(model.action_score_calls for model in family) != 0
    ):
        raise _fail("native call counts do not match the study design")


def _runner_scope(condition: Conditioner) -> str:
    """Identity of the conditioning a cached rerun was computed with."""
    if condition is condition_loglikelihood:
        return str(admitted_root())
    return condition.__qualname__


@cache
def _replay(
    config: SynapticConfig,
    layout: SynapticLayout,
    model_sha: str,
    precision: PrecisionLayout,
    precision_sha: str,
    condition: Conditioner,
    scope: str,
) -> tuple[Arrays, Arrays]:
    """Rerun both studies; a pure function of its arguments, so one pass per process.

    ``scope`` names the admitted runner root and keeps a rerun through one source
    from answering for another.
    """
    del scope
    authored = (layout, model_sha)
    screen = (precision, precision_sha)
    paired = run_synaptic_study(
        config, authored=authored, condition=condition, learning=screen
    )
    crossed = run_synaptic_crossed(
        config, authored=authored, condition=condition, learning=screen
    )
    return paired.arrays, crossed.arrays


def check_replayed(
    label: str, retained: Arrays, replayed: Mapping[str, FloatArray]
) -> None:
    """Every retained array equals its rerun: decisions exactly, scores to tolerance."""
    if set(retained) != set(replayed):
        raise _fail(f"{label} roster differs from the native rerun")
    for name in sorted(retained):
        kept, again = retained[name], replayed[name]
        if kept.shape != again.shape:
            raise _fail(f"{label} {name} has the wrong shape for the native rerun")
        agrees = (
            np.array_equal(kept, again)
            if name in DISCRETE
            else np.allclose(kept, again, rtol=REPLAY_REL, atol=REPLAY_ABS)
        )
        if not agrees:
            gap = float(np.max(np.abs(kept - again)))
            raise _fail(
                f"{label} {name} does not replay from the native conditioning "
                f"(largest difference {gap:.3g})"
            )


def check_synaptic(
    output: Path,
    receipt: SystemsReceipt,
    root: Path = ROOT,
    condition: Conditioner = condition_loglikelihood,
) -> None:
    """Admit both synaptic archives, then replay their decisions and conditioning.

    ``condition`` is the conditioner of the rerun. Acceptance of a production run
    uses the pinned native runner; a bounded test passes the closed-form reference.
    """
    _ = _digest(receipt, CONFIG, root)
    model_sha = _digest(receipt, MODEL, root)
    precision_sha = _digest(receipt, PRECISION, root)
    config = load_synaptic_config(root / CONFIG)
    layout = parse_authored_layout((root / MODEL).read_text(encoding="utf-8"))
    precision = parse_precision_source((root / PRECISION).read_text(encoding="utf-8"))
    precision.check_config(config)
    for stem in (PAIRED, CROSSED):
        for suffix in (".npz", ".json"):
            relative = stem + suffix
            digest = receipt.outputs.get(relative)
            if digest is None:
                raise _fail(f"{relative} is not bound by the receipt")
            check_bound_artifact(output, relative, digest, receipt)
    paired = _admit(output, PAIRED + ".npz", _shapes(config, 2, False))
    crossed = _admit(output, CROSSED + ".npz", _shapes(config, len(ARMS), True))
    expected: FloatArray = np.asarray(layout.expected_contacts, dtype=np.float64)
    streams = _Streams(config, expected)
    _check_paired(paired, config, layout, precision, streams)
    _check_crossed(crossed, config, layout, precision, streams)
    _check_reproduction(paired, crossed)
    for stem, claimed, computed in (
        (
            PAIRED,
            _summary(output, PAIRED + ".json"),
            paired_summary(config, paired, model_sha, (precision, precision_sha)),
        ),
        (
            CROSSED,
            _summary(output, CROSSED + ".json"),
            crossed_summary(config, crossed, model_sha, (precision, precision_sha)),
        ),
    ):
        if not summaries_agree(computed, claimed):
            raise _fail(f"{stem}.json does not match its archive")
    _check_calls(receipt, config)
    again_paired, again_crossed = _replay(
        config,
        layout,
        model_sha,
        precision,
        precision_sha,
        condition,
        _runner_scope(condition),
    )
    check_replayed("paired", paired, again_paired)
    check_replayed("crossed", crossed, again_crossed)
