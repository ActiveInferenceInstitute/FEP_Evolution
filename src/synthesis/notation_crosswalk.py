"""Render the reader's crosswalk from the mathematical and concept registries."""

from typing import Final

from .notation import symbols
from .ontology import ConcordanceError, OntologyConcordance, source_url

_Row = tuple[tuple[str, ...], str, str | None]
_GROUPS: Final[tuple[tuple[str, str, tuple[_Row, ...]], ...]] = (
    (
        "lifetime",
        "Within a lifetime",
        (
            (
                ("world_A", "world_B"),
                "Physical cue and state-transition kernels.",
                "generative_process",
            ),
            (
                ("A",),
                "Agent likelihood. Columns index hidden states, rows outcomes.",
                "likelihood",
            ),
            (
                ("B",),
                "Agent predictive transition. Indices are next state, current state, action.",
                "transition",
            ),
            (
                ("C",),
                "Preferred outcome law, normalized from the authored utility vector.",
                "preference",
            ),
            (
                ("D", "d"),
                "Initial agent state prior and prior at the current update.",
                "prior",
            ),
            (
                ("o", "posterior", "Z"),
                "Observed cue, conditional state posterior, and its positive evidence.",
                "posterior",
            ),
            (
                ("F",),
                "Variational free energy for a given observation, in nats.",
                "variational_free_energy",
            ),
            (
                ("G", "policy", "precision"),
                "Prospective action score and action law. Policy precision scales scores in inverse nats.",
                "expected_free_energy",
            ),
            (
                ("filter_posterior", "sensor_precision"),
                "Filtered phase belief and sensor-specific Gaussian inverse variance.",
                "precision",
            ),
        ),
    ),
    (
        "scales",
        "Across generations and scales",
        (
            (
                ("p", "selection_law", "weight"),
                "Ancestral law, law after selection, and weights from the separate reproductive map.",
                "selection",
            ),
            (
                ("transmission_matrix", "z", "descendant_z"),
                "Column-stochastic transmission, parental trait, and mean assigned descendant trait.",
                "conditional_offspring_law",
            ),
            (
                ("population", "chain_kernel", "family_pair_probability"),
                "Haploid census size, row-stochastic count transition, and immediate pair coalescence probability.",
                "finite_population_census",
            ),
            (
                ("phenotypic_covariance", "genetic_covariance", "gradient"),
                "Phenotypic covariance fits selection gradients. Additive genetic covariance maps gradients to inherited response.",
                "additive_trait_covariance",
            ),
            (
                ("switch_matrix", "switch_growth"),
                "Environment-specific offspring matrix with cue-driven switching; log growth per generation along a history.",
                "phenotypic_switching",
            ),
            (
                ("generator", "aggregation", "lifting"),
                "Fine generator, partition, and stationary conditional lift in the Moran reduction.",
                "coarse_graining",
            ),
            (
                ("rg_fine_kl", "rg_visible_kl", "rg_hidden_kl"),
                "Fine, retained, and within-block relative entropy, all in nats.",
                "relative_entropy",
            ),
            (
                ("marked_step", "encounter_evidence", "encounter_coarse_record"),
                "Record-weighted transition, evidence and pooled report.",
                None,
            ),
            (
                ("eco_resource", "eco_diagram_state", "eco_resource_kernel"),
                "Shared resource, ecological state, and physical resource update conditional on joint action.",
                "niche_construction",
            ),
            (
                ("state_channel", "density_operator", "operator_channel"),
                "Classical state channel, finite density operator, and the explicit lift of the channel to density operators.",
                None,
            ),
        ),
    ),
)
_QUALIFICATION: Final = {"definition_present": "defined", "label_only": "label only"}


TABLE_STYLE: Final = r"\begingroup\small\setlength{\LTpre}{2pt}\setlength{\LTpost}{2pt}"
END_STYLE: Final = r"\endgroup"


def crosswalk_tables(
    concordance: OntologyConcordance,
) -> tuple[tuple[str, str, str], ...]:
    """One pipe table per group as (key, title, table), linking uses to pinned targets."""
    catalog = {symbol.key: symbol.tex for symbol in symbols()}
    mappings = {mapping.id: mapping for mapping in concordance.mappings}
    ontology = concordance.sources["active_inference_ontology"]
    cognitive = concordance.sources["cognitive"]
    groups: list[tuple[str, str, str]] = []
    for key, title, rows in _GROUPS:
        lines = [
            "| Symbols | Meaning in this study | Ontology ID and status | Cognitive heading |",
            "|:--------------|:---------------------------------------|:-------------------------|:----------------------|",
        ]
        for keys, meaning, mapping_id in rows:
            term = heading = "—"
            try:
                notation = ", ".join(f"${catalog[name]}$" for name in keys)
                if mapping_id is not None:
                    mapping = mappings[mapping_id]
                    target = mapping.ontology
                    page = mapping.cognitive
                    term = (
                        f"[{target.term_id}]({source_url(ontology, target.path)}) "
                        f"({target.relation}, {_QUALIFICATION[target.qualification]})"
                    )
                    heading = f"[{page.heading}]({source_url(cognitive, page.path)})"
            except KeyError as error:
                raise ConcordanceError(
                    f"Unregistered notation crosswalk target: {error.args[0]}"
                ) from error
            cells = (notation, meaning, term, heading)
            lines.append(
                "| " + " | ".join(cell.replace("|", r"\|") for cell in cells) + " |"
            )
        groups.append((key, title, "\n".join(lines)))
    return tuple(groups)


def render_notation_crosswalk(concordance: OntologyConcordance) -> str:
    """Both groups in one block, each under its title, in a compact table style."""
    groups = [
        f"**{title}**\n\n{table}" for _, title, table in crosswalk_tables(concordance)
    ]
    return "\n\n".join(
        (
            f"```{{=latex}}\n{TABLE_STYLE}\n```",
            *groups,
            f"```{{=latex}}\n{END_STYLE}\n```",
        )
    )
