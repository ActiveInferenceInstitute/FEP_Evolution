"""Nine scientific concordances with explicit recovery and evidence distinctions."""

from dataclasses import dataclass
from typing import Literal

from .analytic_witnesses import FIXATION_CENSUS
from .paired_counts import MISSES
from .rg_survival import CYCLE_LAG

type Diagram = Literal[
    "price",
    "drift",
    "inheritance",
    "bayes",
    "switching",
    "learning",
    "moran",
    "ecology",
    "operator",
]


@dataclass(frozen=True, slots=True)
class DomainCard:
    key: Diagram
    section: int
    title: str
    classical: str
    extension: str
    witness: str
    equation: str
    recovery: str
    evidence: str
    law: str
    """Short name of the classical law, for the cover."""
    brief: str
    """Two-line finding for the cover, wrapped by hand."""
    finding: str
    """One-line finding for the concordance card, worded as the Results state it."""


@dataclass(frozen=True, slots=True)
class AbstractPage:
    stem: str
    title: str
    subtitle: str
    cards: tuple[DomainCard, DomainCard, DomainCard]


def concordance_pages() -> tuple[AbstractPage, AbstractPage, AbstractPage]:
    """Write analytical recoveries and synthetic checks without study outcome numbers."""
    return (
        AbstractPage(
            "concordance-populations",
            "Population change and inheritance",
            "Name the parent census, the inherited carrier and any event used to select trajectories.",
            (
                DomainCard(
                    "price",
                    3,
                    "Price accounting separates selection from transmission",
                    "Weight parent traits z by\nreproductive output w.\nTrack assigned descendants.",
                    "Weight life stages by value.\nKeep reproduction and trait\ntransmission separate.",
                    "Hold the tree fixed. Compare\nfounder-followed paths and\nsamples of descendants.",
                    r"$\Delta\bar z=\operatorname{Cov}_p(w,z)/\bar w+\mathbb{E}_{p^{\mathrm{sel}}}[\mathbb{E}(z'\mid g)-z]$",
                    "Stage weighting only: the stage projection and its reproductive values for each type.",
                    "Tree arithmetic and Lean reweighting. Sampling rules change path probabilities.",
                    "Price equation",
                    "Selection and transmission\nare separate terms.",
                    "Selection and transmission are separate terms; descendant sampling reweights paths.",
                ),
                DomainCard(
                    "drift",
                    4,
                    "Wright–Fisher counts under fixation ascertainment",
                    "At a fixed parental count,\nneutral offspring counts\nfollow a binomial law.",
                    "Weight each next count by\nits chance of fixation by\nthe recorded deadline.",
                    "Hold the start fixed.\nCompare the count laws\nshown above.",
                    r"$K^{[T]}(j\mid i)=K(j\mid i)h_{T-1}(j)/h_T(i)$",
                    "The conditional law requires positive fixation probability by the deadline.",
                    f"Census of {FIXATION_CENSUS} copies: enumeration and Lean terminal reweighting check the law.",
                    "Wright–Fisher drift",
                    "Sampling lineages that fix\nshifts the early course.",
                    "Sampling only lineages that later fix changes the apparent early neutral course.",
                ),
                DomainCard(
                    "inheritance",
                    5,
                    "Lande–Arnold gradients and the additive response",
                    "Project relative fitness on\nphenotypes. P is phenotypic\ncovariance, β the slope.",
                    "Separate breeding value a\nfrom phenotype z. Include\ngenetic covariance G.",
                    "Compare inherited change.\nVary residual covariance\nand transmission.",
                    r"$S=P\beta,\qquad\Delta\bar a=G\beta+\operatorname{Cov}(a,\varepsilon)+T$",
                    "The additive breeder prediction needs residual covariance and transmission bias to vanish.",
                    "Exact finite regression control. Singular P leaves gradient directions unidentified.",
                    "Lande–Arnold",
                    "A gradient forecast needs\nvanishing residual covariance.",
                    "A gradient predicts the inherited response only under stated covariance conditions.",
                ),
            ),
        ),
        AbstractPage(
            "concordance-inference",
            "Inference, growth and adaptation",
            "Compare what a record reveals about hidden states, growth and adaptive change.",
            (
                DomainCard(
                    "bayes",
                    2,
                    "Bayesian conditioning with paired observations",
                    "Weight each state by the\nrecord likelihood. Normalize\nby the evidence.",
                    "Read the same census again.\nUse joint evidence to update\nthe biological state law.",
                    f"Keep every report-pair\nprobability equal. Compare\nloss after {MISSES} missed reads.",
                    r"$q^\star(h\mid o)=p(h)L_o(h)/Z_o,\qquad F(q)=D_{\mathrm{KL}}(q\Vert p(h\mid o))-\log Z_o$",
                    "Paired reads: specific, conditionally independent, overlapping reads identify cause mass.",
                    "Equal paired-record laws can yield different forecasts when reads are dependent.",
                    "Bayes conditioning",
                    "Selection matches conditioning\nonly for likelihood weights.",
                    "Selection equals conditioning only when weights are proportional to a stated likelihood.",
                ),
                DomainCard(
                    "switching",
                    6,
                    "Kelly–Cohen growth in a shared fluctuating environment",
                    "Multiply reproductive\nmatrices in world order.\nThen take log abundance.",
                    "Fix the GNN model. Vary the\nphysical cue and compare\nretaining or switching.",
                    "Enumerate world histories.\nCompare cue-conditioned and\ncue-blind diversification.",
                    r"$n_{t+1}=M_{e_t}n_t,\qquad\Lambda_T=\mathbb{E}[\log((\mathbf{1}^{\mathsf{T}}n_T)/(\mathbf{1}^{\mathsf{T}}n_0))]/T$",
                    "Shared Markov world, positive totals, and private draws averaged in a cohort.",
                    "Native GNN and exact histories compare policy scores with realized growth.",
                    "Kelly–Cohen growth",
                    "Whether a cue helps depends\non reliability and persistence.",
                    "Whether a cue helps growth depends on cue reliability, persistence and switching cost.",
                ),
                DomainCard(
                    "learning",
                    7,
                    "State filtering, precision learning and synaptic change",
                    "Filter a hidden state with\na transition and likelihood\nat fixed parameter values.",
                    "GNN conditions on phase.\nResidual precision and\ncontacts adapt separately.",
                    "Hold contacts fixed as a\ncontrol. Score predictions\non a separate sequence.",
                    r"$q_t(s)\propto A(o_t\mid s)[Bq_{t-1}](s),\qquad\mathrm{precision}\neq\mathrm{state\ belief}$",
                    "Specify observation and contact laws. Score a separate held-out sequence.",
                    "The synthetic comparison tests held-out prediction under declared parameters.",
                    "Filtering, learning",
                    "Contact change is separate\nfrom state filtering.",
                    "Changing contacts alters held-out prediction, apart from fast state estimation.",
                ),
            ),
        ),
        AbstractPage(
            "concordance-systems",
            "Scale, ecology and probability",
            "Choose the census clock, state partition and observation protocol before reducing a model.",
            (
                DomainCard(
                    "moran",
                    8,
                    "Renormalization depends on the census clock and record",
                    "Moran birth–death rates\ndefine the fine census and\nits physical event clock.",
                    "Track evidence, survivor\ncomposition and the state\nneeded at the next census.",
                    f"Compare a reduction at\nlag {CYCLE_LAG} with successive\nper-census reductions.",
                    r"$D_{\mathrm{KL}}(J\Vert\widetilde J)=D_{\mathrm{KL}}(\mathrm{Bern}(Z)\Vert\mathrm{Bern}(\widetilde Z))+Z D_{\mathrm{KL}}(\rho\Vert\widetilde\rho)$",
                    f"Cycle: a reduction over {CYCLE_LAG} censuses recovers the forecast.",
                    "Repeated reduction loses the cycle phase. Moran threshold bins show transient error.",
                    "Moran reduction",
                    "Coarse forecasts can fail;\na full cycle can recover.",
                    "Thresholds lose accuracy; in a cyclic example a full-cycle reduction recovers it.",
                ),
                DomainCard(
                    "ecology",
                    9,
                    "Ecological first exit, follow-up and detection",
                    "An inherited resource can\nchange reproduction across\nsuccessive censuses.",
                    "Track first loss or fixation.\nDeclare the last census and\nwhat a visit can detect.",
                    "Separate a skipped visit\nfrom a missed detection\nand a confirmed outcome.",
                    r"$\mathrm{Pr}(R_t\mid\tau>T)\ \propto\ \mathrm{Pr}(R_t,\tau>t)\,\mathrm{Pr}(\tau>T\mid R_t,\tau>t)$",
                    "An event at the observation limit remains visible when the census detects its cause.",
                    "Compare the event clock, the survey schedule, and observer dependence separately.",
                    "Ecological feedback",
                    "Cue use alters the shared\nresource and inherited types.",
                    "Cue use alters the shared resource and the types that later generations inherit.",
                ),
                DomainCard(
                    "operator",
                    10,
                    "Classical transport and measurement order",
                    "A stochastic channel K\ntransports a classical law p\non stated outcome labels.",
                    "Encode p on a diagonal.\nConstruct the corresponding\ntrace-preserving channel.",
                    "Recover classical transport.\nSeparately compare opposite\ninstrument orders.",
                    r"$\mathcal{E}_K(\operatorname{diag}p)=\operatorname{diag}(Kp),\qquad p'=Kp$",
                    "Use the same outcome labels for each instrument order.",
                    "Exact diagonal recovery and a separate calculation for ordered instruments.",
                    "Classical transport",
                    "Order effects need no\nnonclassical substrate.",
                    "Classical transport is recovered; order effects need no nonclassical substrate.",
                ),
            ),
        ),
    )
