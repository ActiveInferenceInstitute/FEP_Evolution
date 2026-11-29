# Model and study configuration

## Model specification and complete configuration

The source-extracted matrices and validated settings in \autoref{tbl:reproduction-configuration} come from the inputs used for reproduction. Transition orientation is stated in the notation catalog.

{{model.matrices}}

The {{types.count}} inherited sensory types use the following likelihoods, with cue rows and hidden-state columns in the order of the authored model. The reversed type interchanges the hidden-state columns of the matched likelihood. Because the authored channel is asymmetric, interchanging the cue rows instead would define a different channel and a different reproductive weight.

{{model.type_likelihoods}}

{{tables.configuration}}

: Study settings used in reproduction. Random seeds, control grids, ensemble sizes and decision horizons are retained with the exact computational outputs. {#tbl:reproduction-configuration}

{{layout.keep_with_next}}

## Biological settings and inheritance assumptions

\autoref{tbl:bio-config-microbial}, \autoref{tbl:bio-config-phenology}, \autoref{tbl:bio-config-life-history}, and \autoref{tbl:bio-config-active-inference} list the configured settings of the {{biological.settings}} biological contexts.

{{bio.configuration}}
