# Authoring the FEP Evolution manuscript

Edit the [manuscript templates](sections/). The explicit section list in [the manuscript order](../../config/manuscript_order.json) controls the combined document. The [domain guide](manuscript-domains.md) defines the corresponding Methods, Results, and Discussion sections. Update those together when a domain moves. The title and author block come from [publication metadata](../../config/publication.json). The full-page graphical concordances follow the cover, ahead of the contents.

## Notation, results, and citations

Use the [notation registry](../../src/synthesis/notation.py) for shared symbols and displayed equations. A display token owns the LaTeX environment and stable label. Use its matching reference token in the prose.

```markdown
{{eq.rg_stationary_visible_slip}}

Equation {{eqref.rg_stationary_visible_slip}} gives the transient retained-bin probability.
```

Use the report registry for numerical results, units, and tables driven by the study. Token provenance links each value to the declared source or retained computation. Add scholarship to [the reference registry](../../config/references.json) and cite it with `[@key]`. The production renderer compiles the bibliography. Use descriptive headings with the existing manuscript structure.

For a prose link across manuscript sections, give the destination heading an explicit Pandoc identifier such as `{#method}` and refer to it as `[the method](#method)`. The assembled body must retain each reference and resolve it to a unique heading.

## Figures, tables, and graphical concordances

A numbered figure uses a caption and a stable `fig:` identifier. Its nearby prose uses the same identifier. Keep the identifier stable when the figure moves or its filename changes.

Public guides link to tracked sources such as the [figure writer](../../src/synthesis/figure_style.py). Show generated paths as code. In a manuscript section, write the image path relative to the reproduction directory. The [Template adapter](../../src/synthesis/template_rendering.py) rewrites it for the staged body.

```markdown
The contributions in \autoref{fig:rg-filtering-budget} separate forecasting from conditional-emission error.

![Joint, forecast, and conditional-emission errors for the declared reductions.](figures/rg-filtering-budget.pdf){#fig:rg-filtering-budget}
```

Explain what was measured or compared, the experimental or synthetic conditions, and the meaning of each panel and uncertainty mark. For a table readers will cite, leave a blank line after the table, then add `: Caption text {#tbl:stable-id}` and refer to it with `\autoref{tbl:stable-id}`. If a registry token emits several tables, the caption belongs to the table it immediately follows. Lookup tables may remain inline.

Link the unnumbered full-page graphical concordances by name with `\hyperlink{front:populations}{populations and inheritance}`, `front:inference`, and `front:systems`. Their targets and physical pages are fixed by the [frontmatter builder](../../src/synthesis/frontmatter.py). See the [native rendering guide](template-rendering.md#numbered-figures-and-prose-references) for compiler and PDF checks.

## Verify an edited manuscript

Run the [full offline release gate](../guides/how-to-use.md#verify-a-release-candidate) on a clean candidate. It checks public links against the Git index before reproduction. After native rendering it follows the manuscript and cover links to the staged figures and checks their bytes against the originals and the Template receipt.

Inspect the cover, graphical concordances, and pages with changed figures or tables. Open representative links in the rendered PDF and check that captions explain the plotted units, comparisons, and uncertainty. Use the PDF and matching receipts from the completed release directory. See the [reproduction guide](../reproduction/current-reproduction.md) and [release workflow](../development/workflow.md).
