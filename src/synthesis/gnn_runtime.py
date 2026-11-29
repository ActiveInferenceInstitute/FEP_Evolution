"""Production execution of hash-admitted GNN semantics, with session receipts.

The adapter scales observation weights in log space before upstream conditioning;
this preserves tiny positive evidence without changing the conditional law. Local
planning orchestration and observed-state Dirichlet statistics are not GNN methods.
"""

import os
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Final, Protocol

import numpy as np
from scipy.special import logsumexp

from .probability import FloatArray, ProbabilityError, centered_log_joint, probability
from .source_admission import SourceReceipt, UpstreamError, verify_source
from .upstream import gnn_source_version

if TYPE_CHECKING:
    from jax import Array


class SemanticRunner(ModuleType):
    """Typed boundary for the pinned upstream numerical entry points."""

    @staticmethod
    def posterior(_weights: FloatArray) -> "Array":
        raise UpstreamError("Admitted runner has no posterior entry point")

    @staticmethod
    def action_scores(
        _a: FloatArray, _b: FloatArray, _c: FloatArray, _q: FloatArray
    ) -> "Array":
        raise UpstreamError("Admitted runner has no action_scores entry point")


class CategoricalTables(Protocol):
    """Validated single-factor tables supplied by CategoricalModel."""

    @property
    def A(self) -> FloatArray: ...
    @property
    def B(self) -> FloatArray: ...
    @property
    def C(self) -> FloatArray: ...
    @property
    def D(self) -> FloatArray: ...


OWNER: Final = "src/gnn/execute/jax/semantic_runner.py"


@dataclass(frozen=True, slots=True)
class ModelExecution:
    model_sha256: str
    posterior_calls: int
    action_score_calls: int


@dataclass(frozen=True, slots=True)
class RuntimeReceipt:
    root: str
    revision: str
    owner_sha256: str
    jax_version: str
    models: tuple[ModelExecution, ...]
    gnn_version: str
    semantics: str = "GNN posterior and raw log-preference utility plus MI; local planning orchestration and Dirichlet statistics"


class _Session:
    """Mutable admission cache and execution counters for a single process session."""

    def __init__(self) -> None:
        self.root: Path | None = None
        self.source: SourceReceipt | None = None
        self.runner: SemanticRunner | None = None
        self.counts: dict[str, list[int]] = {}


_SESSION: Final = _Session()


def reset_session(root: Path | str | None = None) -> None:
    """Start a fresh receipt epoch; admission occurs on the first actual operation."""
    _SESSION.root = None if root is None else Path(root).resolve()
    _SESSION.source = None
    _SESSION.runner = None
    _SESSION.counts.clear()


def admitted_root() -> Path:
    """Return the session GNN root, or the resolved ``GNN_ROOT`` when none is set.

    Model loading and posterior/score execution share this root, so an authored
    model is always extracted from the same pinned source that runs it.
    """
    configured = _SESSION.root
    if configured is None:
        root = os.environ.get("GNN_ROOT")
        if not root:
            raise UpstreamError("Production inference requires GNN_ROOT")
        configured = Path(root).resolve()
    return configured


def _admit() -> SemanticRunner:
    configured = admitted_root()
    if _SESSION.source is not None and _SESSION.source.root != str(configured):
        raise UpstreamError(
            "GNN root changed during session; reset_session is required"
        )
    if _SESSION.source is None:
        source = verify_source(configured, "gnn")
        runner = SemanticRunner("_fep_evolution_production_gnn")
        exec(  # noqa: S102 - execute only bytes admitted by the pinned source receipt
            compile(source.read_owner(OWNER), str(configured / OWNER), "exec"),
            runner.__dict__,
        )
        _SESSION.source, _SESSION.runner = source, runner
    # Recheck source bytes before every operation, including calls through the cached admitted module.
    _ = _SESSION.source.read_owner(OWNER)
    if _SESSION.runner is None:
        raise UpstreamError("GNN admission did not produce an executable runner")
    return _SESSION.runner


def model_identity(model: CategoricalTables) -> str:
    """Hash exact admitted float64 tables and shapes for model-level attribution."""
    digest = sha256()
    for values in (model.A, model.B, model.C, model.D):
        digest.update(str(values.shape).encode())
        digest.update(values.astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


def runtime_receipt() -> RuntimeReceipt:
    """Snapshot actual completed operations without causing an inference call."""
    source = _SESSION.source
    if source is None:
        raise UpstreamError("No GNN production execution has been admitted")
    _ = source.read_owner(OWNER)
    import jax

    return RuntimeReceipt(
        source.root,
        source.revision,
        dict(source.owners)[OWNER],
        jax.__version__,
        tuple(
            ModelExecution(key, *counts)
            for key, counts in sorted(_SESSION.counts.items())
        ),
        gnn_source_version(source),
    )


def infer(
    model: CategoricalTables, observation: int, prior: FloatArray
) -> tuple[FloatArray, float]:
    """Run actual GNN posterior on positive scaled observation weights in x64."""
    p = probability(prior, name="prior")
    if (
        p.shape != model.D.shape
        or type(observation) is not int
        or not 0 <= observation < model.A.shape[0]
    ):
        raise ProbabilityError("prior dimension or observation index invalid")
    likelihood: FloatArray = np.asarray(model.A[observation], dtype=np.float64)
    logs: FloatArray = np.full(p.shape, -np.inf)
    _ = np.log(likelihood, out=logs, where=likelihood > 0)
    return condition_loglikelihood(p, logs, model_identity(model))


def condition_loglikelihood(
    prior: FloatArray, log_likelihood: FloatArray, model_fingerprint: str
) -> tuple[FloatArray, float]:
    """Condition finite-state beliefs on categorical or continuous observations.

    The caller fingerprints its generative model. Log likelihoods can be finite
    or negative infinity; density likelihoods may exceed one. Scaling is only a
    numerical conditioning device, never repair of authored probabilities.
    """
    if re.fullmatch(r"[0-9a-f]{64}", model_fingerprint) is None:
        raise ProbabilityError("model fingerprint must be a lowercase SHA256 digest")
    weighted, shift = centered_log_joint(prior, log_likelihood)
    with np.errstate(under="ignore"):
        centered_evidence: np.float64 = logsumexp(weighted)
        scaled: FloatArray = np.exp(weighted - np.max(weighted))
    evidence = shift + float(centered_evidence)
    runner = _admit()
    import jax

    with jax.enable_x64(True):
        result: FloatArray = np.asarray(runner.posterior(scaled))
    result = probability(result, name="GNN posterior")
    _SESSION.counts.setdefault(model_fingerprint, [0, 0])[0] += 1
    return result, evidence


def action_values(
    model: CategoricalTables, belief: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return GNN negative EFE and MI from real utility and zero-utility calls.

    Subtracting MI from the real score produces preference-only ablation values;
    no independent NumPy policy score substitutes for upstream execution.
    """
    q = probability(belief, name="belief")
    if q.shape != model.D.shape:
        raise ProbabilityError("belief dimension must match model states")
    runner = _admit()
    import jax

    with jax.enable_x64(True):
        c: FloatArray = np.log(model.C)
        scores: FloatArray = np.asarray(runner.action_scores(model.A, model.B, c, q))
        information: FloatArray = np.asarray(
            runner.action_scores(model.A, model.B, np.zeros_like(c), q)
        )
    if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(information)):
        raise ProbabilityError("GNN returned nonfinite action scores")
    _SESSION.counts.setdefault(model_identity(model), [0, 0])[1] += 2
    return scores, information
