# Open items

Near-term scientific and engineering items. Longer-term research directions with their acceptance criteria are in [roadmap](docs/development/roadmap.md); this list holds work that is already scoped.

- [ ] **Add published page numbers to the Fields (2026) quotations.** The quotations match the revised manuscript. Page numbers need the typeset article, so they wait until that article has been read in its published form.
- [ ] **Decide the lower rate bound of the foraging belief grid.** The bound in [config/foraging.json](config/foraging.json) sets the discretization floor reported in the Methods. A lower bound shrinks that floor and changes the authored [foraging belief model](models/foraging_belief.md), so the decision needs the Methods and the model audit to be regenerated together.
- [ ] **Tag the PDF for accessibility.** Tagging is a property of the renderer in the pinned [docxology/template](https://github.com/docxology/template) source, so the work depends on that project and on a revision pin update here.
