{{document.synthesis_break}}

# Reading guide to notation and ontology {.unnumbered}

{{sym.p}} is a population or fine-scale law and {{sym.q}} is an agent recognition law or a comparison law. The star on {{sym.world_A}} and {{sym.world_B}} marks the physical world. The subscript on {{sym.A}} specifies inherited agent type.

\autoref{tbl:reading-guide} lists index convention, orientation, and units for the most used symbols. A column-stochastic matrix has columns that sum to one and maps a source index to a destination index. A row-stochastic matrix has rows that sum to one. The count-chain kernels use blackboard bold, the ecological kernels use sans-serif, and the transmission and coarse-time kernels use plain capitals with a distinguishing subscript, so the {{notation.kernel_families}} processes do not share a glyph.

{{tables.reading_guide}}

: Index convention, orientation, and units for the most used symbols. Probabilities are dimensionless and information quantities are in nats. {#tbl:reading-guide}

Pinned ontology IDs carry a curated relation and record whether a primary definition is present [@ontology2023]. Linked cognitive headings give context. A dash indicates a local construction. \autoref{tbl:crosswalk-lifetime} maps the symbols used within a lifetime and \autoref{tbl:crosswalk-scales} maps those used across generations and scales.

{{layout.crosswalk_begin}}

{{ontology.notation_crosswalk.lifetime}}

: Symbols used within a lifetime, with the curated relation to a pinned ontology term and the linked cognitive heading. {#tbl:crosswalk-lifetime}

{{ontology.notation_crosswalk.scales}}

: Symbols used across generations and scales, with the curated relation to a pinned ontology term and the linked cognitive heading. {#tbl:crosswalk-scales}

{{layout.crosswalk_end}}

In figures, `C` and `L` denote {{sym.aggregation}} and {{sym.lifting}}. Fine, coarse, and hidden KL correspond to {{sym.rg_fine_kl}}, {{sym.rg_visible_kl}}, and {{sym.rg_hidden_kl}}. The ecology panel denotes the resource by {{sym.eco_resource}}. In variational selection {{sym.candidate_law}} is a candidate law on ancestral types. The supplement gives the full catalog and mapping scope.
