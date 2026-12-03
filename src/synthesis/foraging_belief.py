"""The foraging belief state as an authored, hash-checked, discretized GNN model.

Rule B of the leaving-rule comparison keeps a belief over the initial reward rate
of a patch. The belief lives on a declared grid of rate levels. The file under
``models/`` authors the grid through its emission table A, the discretized prior
D and the transition B, and the pinned GNN extractor reads them with strict
probability validation. The levels are recovered from the extracted A, never
taken from the configuration; the configuration only declares the design the
file must equal.

Rewards are a Poisson process of intensity ``lambda0 exp(-t / tau)``. The
initial rate ``lambda0`` is static inside a patch, so the transition is the
identity and the decay enters through the exposure of each bin. The authored A
is the count-class emission at one reference exposure, the bin width. A bin with
exposure ``e`` has the emission of the same Poisson law at ``lambda_j e``. The
fitted decay constant ``tau`` rescales that exposure, so no fixed table can
carry it and the recursion rebuilds the per-bin emission from the extracted
levels. Conditioning the discretized prior on every bin telescopes to

    q_j  proportional to  D_j  lambda_j^n  exp(-lambda_j L),

with ``n`` the rewards so far and ``L = tau (1 - exp(-t / tau))`` the exposure.
The reward-rate rule evaluates this closed form on the extracted tables; the
native GNN posterior is checked against it in the dedicated model audit.
"""

import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib import import_module
from math import exp, isfinite, log
from pathlib import Path
from typing import Final, Protocol, cast

import numpy as np
from pydantic import JsonValue
from scipy.special import gammainc, gammaincc, gammaln, logsumexp

from .gnn_runtime import admitted_root, model_identity
from .probability import FloatArray, ProbabilityError, probability, stochastic
from .source_admission import UpstreamError
from .source_lineage import ROOT
from .upstream import load_gnn_model

MODELS: Final = ROOT / "models"
BELIEF_MODEL: Final = "foraging_belief.md"
LEVEL_TOLERANCE: Final = 1e-9
"""Relative bound between levels recovered from the file and the declared grid."""
NORMALIZATION_SLACK: Final = 1e-4
"""Bound on the mass the midpoint rule gains or loses at the end cells before the
final division; it is of order the squared log step times the end density."""
TOP_MASS_LIMIT: Final = 1e-6
"""Largest decayed posterior mass the top level may hold; more means the grid
truncates a reported estimate."""
SERIALIZATION_DIGITS: Final = 80
"""Private decimal precision for canonical tables before rounding to binary64."""
TABLE_TOLERANCE: Final = 1e-12
"""Absolute bound between an authored table and the table its design implies."""


class _CanonicalReal(Protocol):
    """Real operations used by the model serializer."""

    def __float__(self) -> float: ...
    def __neg__(self) -> "_CanonicalReal": ...
    def __abs__(self) -> "_CanonicalReal": ...
    def __add__(self, other: "_CanonicalReal | int", /) -> "_CanonicalReal": ...
    def __sub__(self, other: "_CanonicalReal | int", /) -> "_CanonicalReal": ...
    def __mul__(self, other: "_CanonicalReal | int", /) -> "_CanonicalReal": ...
    def __truediv__(self, other: "_CanonicalReal | int", /) -> "_CanonicalReal": ...
    def __pow__(self, other: "_CanonicalReal", /) -> "_CanonicalReal": ...
    def __le__(self, other: int, /) -> bool: ...
    def __gt__(self, other: float, /) -> bool: ...


class _CanonicalMath(Protocol):
    """The real-valued subset of the private mpmath context."""

    dps: int
    inf: _CanonicalReal

    def mpf(self, value: float, /) -> _CanonicalReal: ...
    def log(self, value: _CanonicalReal, /) -> _CanonicalReal: ...
    def exp(self, value: _CanonicalReal, /) -> _CanonicalReal: ...
    def gamma(self, value: _CanonicalReal, /) -> _CanonicalReal: ...
    def gammainc(
        self,
        shape: _CanonicalReal | int,
        lower: _CanonicalReal | int,
        upper: _CanonicalReal,
        /,
        *,
        regularized: bool,
    ) -> _CanonicalReal: ...
    def fsum(self, values: Iterable[_CanonicalReal], /) -> _CanonicalReal: ...
    def isfinite(self, value: _CanonicalReal, /) -> bool: ...


def level_grid(levels: int, low: float, high: float) -> FloatArray:
    """Geometric grid of rate levels in events per second."""
    if levels < 2 or not 0.0 < low < high:
        raise ProbabilityError("the rate grid needs two levels and 0 < low < high")
    grid: FloatArray = np.exp(np.linspace(log(low), log(high), levels))
    return grid


def prior_masses(nodes: FloatArray, shape: float, rate_s: float) -> FloatArray:
    """Gamma prior mass of each level by the midpoint rule in the log rate.

    In ``u = log lambda`` the density of a Gamma prior is smooth for every shape,
    so the midpoint rule on the geometric grid converges geometrically. The mass
    below the first cell edge and above the last is added to the end levels. The
    midpoint sum differs from the exact mass by an end-cell term of order the
    squared log step, so the masses are divided by their total.
    """
    if shape <= 0.0 or rate_s <= 0.0 or nodes.size < 2:
        raise ProbabilityError("the prior needs positive parameters and two levels")
    step = log(nodes.item(1) / nodes.item(0))
    log_density: FloatArray = (
        shape * log(rate_s)
        + shape * np.log(nodes)
        - rate_s * nodes
        - float(gammaln(shape))
    )
    mass: FloatArray = np.exp(log_density) * step
    edge_low = nodes.item(0) * exp(-step / 2.0)
    edge_high = nodes.item(-1) * exp(step / 2.0)
    mass[0] += float(gammainc(shape, rate_s * edge_low))
    mass[-1] += float(gammaincc(shape, rate_s * edge_high))
    total = float(np.sum(mass))
    if not np.isfinite(total) or total <= 0.0 or abs(total - 1.0) > NORMALIZATION_SLACK:
        raise ProbabilityError("the discretized prior is not close to normalized")
    result: FloatArray = mass / total
    return result


def count_emission(nodes: FloatArray, exposure_s: float, classes: int) -> FloatArray:
    """Column-stochastic Poisson count classes at ``lambda_j * exposure_s``.

    Rows ``0 .. classes - 2`` are exact counts. The last row is the overflow class
    of ``classes - 1`` or more events and takes the remaining mass.
    """
    if classes < 3 or exposure_s <= 0.0:
        raise ProbabilityError("the emission needs three classes and an exposure")
    mean: FloatArray = nodes * exposure_s
    rows: list[FloatArray] = []
    for count in range(classes - 1):
        log_pmf: FloatArray = count * np.log(mean) - mean - float(gammaln(count + 1.0))
        rows.append(np.exp(log_pmf))
    tail: FloatArray = np.asarray(gammainc(classes - 1.0, mean), dtype=np.float64)
    emission: FloatArray = np.stack((*rows, tail))
    return emission


def count_log_likelihood(
    nodes: FloatArray, counts: int, exposure_s: float, classes: int
) -> FloatArray:
    """Log probability of one observed count class under every level."""
    if not 0 <= counts < classes - 1:
        raise ProbabilityError("a bin count reached the overflow class")
    mean: FloatArray = nodes * exposure_s
    result: FloatArray = counts * np.log(mean) - mean - float(gammaln(counts + 1.0))
    return result


def _numbers(values: FloatArray) -> str:
    listed: list[float] = values.ravel().tolist()
    return ", ".join(repr(float(v)) for v in listed)


def _matrix(values: FloatArray) -> str:
    rows = ", ".join(
        "[" + _numbers(cast(FloatArray, values[index])) + "]"
        for index in range(values.shape[0])
    )
    return "[" + rows + "]"


@dataclass(frozen=True, slots=True)
class BeliefDesign:
    """Declared design of the authored file; the file must equal what it implies."""

    levels: int
    low: float
    high: float
    classes: int
    exposure_s: float
    shape: float
    rate_s: float

    @property
    def nodes(self) -> FloatArray:
        """Rate levels, events per second."""
        return level_grid(self.levels, self.low, self.high)

    @property
    def prior(self) -> FloatArray:
        """Discretized prior masses."""
        return prior_masses(self.nodes, self.shape, self.rate_s)

    @property
    def emission(self) -> FloatArray:
        """Count-class emission at the reference exposure."""
        return count_emission(self.nodes, self.exposure_s, self.classes)

    def _serialization_tables(self) -> tuple[FloatArray, FloatArray]:
        """Evaluate the same laws without platform libm or SIMD rounding."""
        if self.levels < 2 or not 0.0 < self.low < self.high or not isfinite(self.high):
            raise ProbabilityError("the rate grid needs two levels and 0 < low < high")
        if self.classes < 3 or self.exposure_s <= 0.0 or not isfinite(self.exposure_s):
            raise ProbabilityError("the emission needs three classes and an exposure")
        if not all(
            isfinite(value) and value > 0.0 for value in (self.shape, self.rate_s)
        ):
            raise ProbabilityError("the prior needs positive parameters and two levels")

        context = cast(Callable[[], _CanonicalMath], import_module("mpmath").MPContext)
        arithmetic = context()
        arithmetic.dps = SERIALIZATION_DIGITS
        low, high, exposure, shape, rate = (
            arithmetic.mpf(value)
            for value in (self.low, self.high, self.exposure_s, self.shape, self.rate_s)
        )
        lower_log = arithmetic.log(low)
        step = (arithmetic.log(high) - lower_log) / (self.levels - 1)
        nodes = [
            low,
            *(
                arithmetic.exp(lower_log + step * index)
                for index in range(1, self.levels - 1)
            ),
            high,
        ]

        columns: list[list[float]] = []
        for node in nodes:
            mean = node * exposure
            mass = arithmetic.exp(-mean)
            column = [float(mass)]
            for count in range(1, self.classes - 1):
                mass *= mean / count
                column.append(float(mass))
            tail = arithmetic.gammainc(self.classes - 1, 0, mean, regularized=True)
            column.append(float(tail))
            columns.append(column)

        gamma = arithmetic.gamma(shape)
        prior_masses = [
            (rate * node) ** shape * arithmetic.exp(-rate * node) * step / gamma
            for node in nodes
        ]
        low_edge = rate * low * arithmetic.exp(-step / 2)
        high_edge = rate * high * arithmetic.exp(step / 2)
        prior_masses[0] += arithmetic.gammainc(shape, 0, low_edge, regularized=True)
        prior_masses[-1] += arithmetic.gammainc(
            shape, high_edge, arithmetic.inf, regularized=True
        )
        total = arithmetic.fsum(prior_masses)
        if (
            not arithmetic.isfinite(total)
            or total <= 0
            or abs(total - 1) > NORMALIZATION_SLACK
        ):
            raise ProbabilityError("the discretized prior is not close to normalized")
        emission = np.asarray(columns, dtype=np.float64).T
        prior = np.array(
            [float(mass / total) for mass in prior_masses], dtype=np.float64
        )
        return emission, prior

    def render(self) -> str:
        """Generate canonical model bytes from the declared design."""
        levels, classes = self.levels, self.classes
        emission, prior = self._serialization_tables()
        rows = ", ".join(
            "[" + ", ".join("[1]" if i == j else "[0]" for j in range(levels)) + "]"
            for i in range(levels)
        )
        return _TEMPLATE.format(
            levels=levels,
            classes=classes,
            low=repr(self.low),
            high=repr(self.high),
            exposure=repr(self.exposure_s),
            shape=repr(self.shape),
            rate=repr(self.rate_s),
            top=classes - 2,
            overflow=classes - 1,
            emission=_matrix(emission),
            transition="[" + rows + "]",
            preference=_numbers(np.zeros(classes)),
            prior=_numbers(prior),
        )


_TEMPLATE: Final = """# Foraging belief over the initial reward rate

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
1.1

## ModelName
ForagingRateBelief

## ModelAnnotation
Hidden state s is the initial reward rate of a patch on a geometric grid of
{levels} levels from {low} to {high} events per second. The observation is the
reward count class in one decision bin of the reference exposure of {exposure}
seconds: counts 0 through {top} and the overflow class of {overflow} or more. A
holds the Poisson probability of each class at the level times the exposure; its
columns sum to one and the first row recovers each level as minus the log of
the entry divided by the exposure. D is the discretized Gamma prior of shape
{shape} and prior exposure {rate} seconds: the midpoint rule in the log rate,
with the mass beyond the end cells placed on the end levels. The rate is fixed
inside a patch, so the single action leaves the state unchanged and B is the
identity. Rewards decay with the elapsed time on an exponential scale that the
study fits; the fit rescales the exposure of each bin and leaves A as authored.
The loader recovers the levels from A and checks that A is the Poisson emission
of those levels at the reference exposure, and the native audit rebuilds the
emission of each bin at its own exposure from the same levels. Leaving a patch,
the logistic hazard and the decay scale are outside this file. C holds raw outcome
utilities and is flat, so no preference enters the belief.

## StateSpaceBlock
s[{levels},1,type=float]
o[{classes},1,type=int]
u[1,1,type=int]
A[{classes},{levels},type=float]
B[{levels},{levels},1,type=float] # B[next_state,previous_state,action]
C[{classes},type=float]
D[{levels},type=float]

## Connections
s > o
u > s
s > s

## InitialParameterization
A = {emission}
B = {transition}
C = [{preference}]
D = [{prior}]

## Equations
q(s|o) = GNN.posterior(D(s)*A(o,s))

## Time
Dynamic
DiscreteTime=t
ModelTimeHorizon=1

## ActInfOntologyAnnotation
A=LikelihoodMapping
B=TransitionMatrix
C=Preferences
D=Prior
s=HiddenState
o=Observation
u=Action

## ModelParameters
num_hidden_states: {levels}
num_obs: {classes}
num_actions: 1
num_timesteps: 1

## Footer
The belief is a discretized categorical model of a Gamma-Poisson posterior and
equals it only up to the grid. The decay time constant, the logistic hazard and
the exposure of each bin are study declarations, not authored here.

## Signature
The execution receipt records actual source SHA256 and numeric fingerprint.
"""


@dataclass(frozen=True, slots=True)
class BeliefModel:
    """Extracted belief tables with the bytes they came from and their provenance.

    ``prior_overridden`` marks a prior that replaced the authored D. A model
    from ``load_generated_belief`` has the levels of another declared design and
    names no committed file.
    """

    file: str
    file_sha256: str
    identity: str
    nodes: FloatArray
    prior: FloatArray
    emission: FloatArray
    exposure_s: float
    prior_overridden: bool = False

    @property
    def levels(self) -> int:
        """Number of rate levels."""
        return int(self.nodes.size)

    @property
    def classes(self) -> int:
        """Number of count classes of the emission."""
        return int(self.emission.shape[0])

    def with_prior(self, shape: float, rate_s: float) -> "BeliefModel":
        """Replace D by the discretized prior of another shape and prior exposure.

        The levels, the emission and B stay as extracted. Only D differs, and it
        is the same function of the recovered levels that generated the file.
        """
        prior = prior_masses(self.nodes, shape, rate_s)
        return replace(self, prior=prior, prior_overridden=True)

    def log_posterior(self, count: FloatArray, exposure: FloatArray) -> FloatArray:
        """Normalized log posterior of every level for each row.

        ``count`` is the number of rewards before the bin and ``exposure`` the
        exposure ``L`` they were observed over. The result has one row per input.
        """
        logs: FloatArray = (
            np.log(self.prior)[None, :]
            + count[:, None] * np.log(self.nodes)[None, :]
            - exposure[:, None] * self.nodes[None, :]
        )
        norm: FloatArray = logsumexp(logs, axis=1, keepdims=True)
        result: FloatArray = logs - norm
        return result

    def posterior(self, count: FloatArray, exposure: FloatArray) -> FloatArray:
        """Normalized posterior of every level for each row.

        The same quantity as ``exp(log_posterior)``, computed with one
        exponential per entry after subtracting the row maximum.
        """
        logs: FloatArray = (
            np.log(self.prior)[None, :]
            + count[:, None] * np.log(self.nodes)[None, :]
            - exposure[:, None] * self.nodes[None, :]
        )
        logs -= logs.max(axis=1, keepdims=True)
        weight: FloatArray = np.exp(logs)
        weight /= weight.sum(axis=1, keepdims=True)
        return weight

    def moments(
        self, count: FloatArray, exposure: FloatArray, scale: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Posterior mean and variance of the initial rate for each row.

        ``scale`` is the factor each mean is later multiplied by, the decay of the
        rate. The grid refuses a row whose scaled top-level mass exceeds
        ``TOP_MASS_LIMIT``, since the grid would then truncate a reported estimate.
        A row whose scale has decayed to nothing cannot be affected.
        """
        posterior = self.posterior(count, exposure)
        top: FloatArray = scale * posterior[:, -1]
        if bool(np.any(top > TOP_MASS_LIMIT)):
            raise ProbabilityError("the posterior reaches the top rate level")
        mean: FloatArray = posterior @ self.nodes
        second: FloatArray = posterior @ (self.nodes**2)
        variance: FloatArray = np.maximum(second - mean**2, 0.0)
        return mean, variance

    def summary(self) -> dict[str, JsonValue]:
        """Ledger of the extracted design and the bytes it came from."""
        return {
            "file": self.file,
            "file_sha256": self.file_sha256,
            "table_identity": self.identity,
            "levels": self.levels,
            "count_classes": self.classes,
            "reference_exposure_s": self.exposure_s,
            "rate_low_per_s": float(self.nodes.item(0)),
            "rate_high_per_s": float(self.nodes.item(-1)),
            "transition": "identity",
            "prior_overridden": self.prior_overridden,
            "levels_per_s": self.nodes.tolist(),
            "D": self.prior.tolist(),
            "A": self.emission.tolist(),
        }


def load_belief_model(
    design: BeliefDesign,
    name: str = BELIEF_MODEL,
    *,
    models_dir: Path = MODELS,
    root: Path | None = None,
) -> BeliefModel:
    """Extract the belief through the admitted GNN source, refusing byte changes.

    The levels come from the extracted A. The file is refused unless its tables
    are the ones the declared design implies: the recovered levels equal the
    declared grid, A is the Poisson emission of those levels, B is the identity
    over a single action, C is flat and D is the declared discretized prior.
    """
    path = models_dir / name
    if (
        Path(name).name != name
        or path.is_symlink()
        or not path.is_file()
        or path.resolve().parent != models_dir.resolve()
    ):
        raise UpstreamError("belief model must be a regular file under models/")
    before = sha256(path.read_bytes()).hexdigest()
    model = load_gnn_model(path, admitted_root() if root is None else root)
    if sha256(path.read_bytes()).hexdigest() != before:
        raise UpstreamError("belief model changed during extraction")
    emission = stochastic(model.A, name="A")
    prior = probability(model.D, name="D")
    if (
        emission.shape != (design.classes, design.levels)
        or prior.shape != (design.levels,)
        or model.B.shape != (design.levels, design.levels, 1)
    ):
        raise UpstreamError("belief model dimensions differ from the declared design")
    first = cast(FloatArray, emission[0])
    if bool(np.any(first <= 0.0)) or bool(np.any(first >= 1.0)):
        raise UpstreamError("the no-event row of A cannot recover the rate levels")
    nodes: FloatArray = -np.log(first) / design.exposure_s
    declared = design.nodes
    if not np.allclose(nodes, declared, rtol=LEVEL_TOLERANCE, atol=0.0):
        raise UpstreamError("levels recovered from A differ from the declared grid")
    if not np.allclose(
        emission,
        count_emission(nodes, design.exposure_s, design.classes),
        rtol=0.0,
        atol=TABLE_TOLERANCE,
    ):
        raise UpstreamError("A is not the Poisson emission of its own levels")
    if not np.array_equal(model.B[:, :, 0], np.eye(design.levels)):
        raise UpstreamError("belief transition must be the identity")
    if not np.allclose(model.C, 1.0 / design.classes, rtol=0.0, atol=TABLE_TOLERANCE):
        raise UpstreamError("belief preferences must be flat")
    if not np.allclose(prior, design.prior, rtol=0.0, atol=TABLE_TOLERANCE):
        raise UpstreamError("D differs from the declared discretized prior")
    return BeliefModel(
        file=f"models/{name}",
        file_sha256=before,
        identity=model_identity(model),
        nodes=nodes,
        prior=prior,
        emission=emission,
        exposure_s=design.exposure_s,
    )


def load_generated_belief(
    design: BeliefDesign, name: str = BELIEF_MODEL
) -> BeliefModel:
    """Extract a variant grid rendered from a declared design.

    A convergence check needs grids of other sizes, and none of them is the
    committed file. Each is rendered by the generator that a test equates with the
    committed file, written to a private directory and read through the same
    strict extraction and the same table checks as the authored file, then
    discarded. The result names no committed file and keeps the digest of the
    bytes it was extracted from.
    """
    with tempfile.TemporaryDirectory(prefix="foraging-belief-") as scratch:
        directory = Path(scratch)
        _ = (directory / name).write_bytes(design.render().encode("utf-8"))
        model = load_belief_model(design, name, models_dir=directory)
    return replace(model, file="generated from the declared design")
