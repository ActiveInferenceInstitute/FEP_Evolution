"""Registry values for the retained atlas and selected current software."""

from pathlib import Path

from .manuscript import ManuscriptValue
from .software import load_software, render_software_note, render_software_rows


def current_values(root: Path) -> tuple[ManuscriptValue, ...]:
    """Declare manuscript paths; execution freshness belongs to artifact receipts."""
    inventory = load_software(root / "config/software_sources.json")
    source = "config/software_sources.json; selected current releases and primary metadata authorities, separate from actual runtime verification"
    values = [
        ManuscriptValue("software.versions", render_software_rows(inventory), source),
        ManuscriptValue(
            "software.versions_note", render_software_note(inventory), source
        ),
    ]
    for key, stem, caption in (
        (
            "selection_information",
            "selection-information-atlas",
            "Finite selection information, Shannon entropy change, a specified variational gap, and common-channel contraction. All quantities are computed from declared finite probability laws.",
        ),
        (
            "transmission_boundary",
            "selection-transmission-boundary",
            "A declared type-flip transmission law can reverse the increase in the same fixed-fitness mean. The marked witness retains p=(0.5, 0.5), w=z=(2, 1), K=[[0, 1], [1, 0]], and the weighted Price contributions.",
        ),
        (
            "replicator_cycling",
            "replicator-cycling-witness",
            "An antisymmetric rock-paper-scissors replicator cycles from distinct initial population laws, limiting universal claims of strict scalar progress.",
        ),
        (
            "gnn_controller",
            "native-gnn-resource-controller",
            "The GNN-authored resource-context controller: explicit tables, native posterior conditioning and EFE action scoring, and restore probabilities obtained by local SciPy softmax of those scores. State priors and outcome preferences have distinct roles; outcome preferences are not reproductive fitness.",
        ),
    ):
        values.append(
            ManuscriptValue(
                "fig.atlas." + key,
                f"![{caption}](atlas/figures/{stem}.pdf){{#fig:atlas-{key.replace('_', '-')} width=100%}}",
                f"atlas/figures/{stem}.pdf; atlas/summary.json; src/synthesis/atlas_figures.py",
            )
        )
    return tuple(values)
