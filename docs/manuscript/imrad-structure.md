# IMRAD structure and domain concordances

The native template renders the author cover, the full-page graphical
abstracts, the unnumbered Abstract, contents, a reading
guide to notation and ontology, Introduction, Methods, Results, Discussion,
Conclusions and author contributions, References and supplements.
The source-order manifest is a complete permutation of the active Markdown
sources, and a Methods file and a Results file for each domain make the parallel
structure explicit.

Each main part opens with a numbered overview, at `1.1` in the Introduction,
`2.1` in Methods, `3.1` in Results, and `4.1` in Discussion. The overview aligns the
scholarly framing, study design, evidence standards, and empirical interpretation.
Each major domain then uses the same subsection number suffix and heading
across all the parts. Its third-level headings are numbered within the
subsection. The contents shows the major subsections for navigation.

Third-level headings keep a fixed grammar within each part, so a reader can predict a
subsection from its title. In the Introduction each domain divides into a
declarative statement of the classical law, a declarative statement of what a
comparison must specify, and a closing question that the later parts answer. In
Methods the headings are noun phrases naming a construction or procedure, and
in Results they are short declarative findings. Methods and Results follow the
same order within a domain, and where a Methods subsection has a Results
counterpart their titles are recognizably paired. In Discussion a heading
states either an interpretation or the empirical test it proposes.

<!-- generated:concordance-domains -->
| Shared domain | Decimal suffix | Methods source | Results source |
|---|---|---|---|
| Bayesian conditioning, reproductive selection, and variational free energy | `.2` | `03_methodology.md` | `07_formal_analysis.md` |
| Price accounting for reproductive selection and trait transmission | `.3` | `03e_formal_interfaces.md` | `04_experimental_results.md` |
| Wright–Fisher sampling, genetic drift, and fixation in finite populations | `.4` | `03g_finite_population_methods.md` | `04f_finite_population_results.md` |
| Lande–Arnold selection gradients and the inherited response | `.5` | `03a_biological_settings.md` | `04a_biological_results.md` |
| Kelly–Cohen growth and cue-driven switching in fluctuating environments | `.6` | `03f_switching_methods.md` | `04e_switching_results.md` |
| Generative filtering, precision learning, and synaptic adaptation | `.7` | `03b_multiscale_gnn.md` | `04b_multiscale_results.md` |
| Moran dynamics, renormalization, and the limits of coarse prediction | `.8` | `03h_coarse_graining_methods.md` | `04g_coarse_graining_results.md` |
| Ecological inheritance and population change through shared resources | `.9` | `03c_ecosystem_methods.md` | `04c_ecosystem_results.md` |
| Classical stochastic channels, operator embeddings, and measurement order | `.10` | `03d_operator_methods.md` | `04d_operator_results.md` |
<!-- /generated:concordance-domains -->

[The Introduction](../../markdown/02_introduction.md) places each domain in its
scholarly context, and [Discussion](../../markdown/05_discussion.md) develops
its biological interpretation. Results leads with analytical concordance and
recoverable classical cases, then describes the executable synthetic witness
and its scope. [The conclusion](../../markdown/06_conclusion.md) supplies the shared
closing synthesis. The formal inventory and numerical supplements remain
separately qualified. [The domain registry](../../config/concordance_domains.json)
and [source-order manifest](../../config/manuscript_order.json) bind this outline
to the actual manuscript files.

The paired-survey results open with a worked example: observation models of
the same cohort assign identical probabilities to every survey report and
predict different next-census loss, so the record alone cannot decide the
forecast.

The first graphical abstract groups Price, Wright-Fisher and Lande-Arnold
concordances; the second groups Bayesian selection, growth and learning; the
third groups dynamical reduction, ecology and operator probability. These are
vector figures generated within reproduction, included before the written abstract and contents by
the admitted template, and checked against actual physical PDF destinations.
See [the domain and front-matter guide](manuscript-domains.md).
