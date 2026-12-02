# Observation windows, classical survival inference and finite coarse dynamics

This note grounds the observation-window construction in the original
papers. The construction defines an explicit observation map for supplied finite
paths and separates a fixed-lag reduced readout from repeated single-step
reduction. Its numerical evidence concerns known synthetic laws. The passive
first-exit and paired-survey models extend the same discipline to report
likelihoods and next-census forecasts (see the [README](../../../README.md#studies-and-their-controls)).

## Primary source access and bibliographic identity

- Kaplan and Meier (1958), *Journal of the American Statistical Association*
  53(282), 457-481. [Original scan](https://jhanley.biostat.mcgill.ca/bios601/SurvivalAnalysis/KaplanMeier1958.pdf),
  printed pages 457-458, inspected. The observed time and event indicator
  distinguish the event from its observation limit. The
  [publisher record](https://www.tandfonline.com/doi/permissions/10.1080/01621459.1958.10501452)
  and [official Crossref metadata](https://api.crossref.org/works/10.1080/01621459.1958.10501452)
  confirm the citation. The online posting date is separate from the original
  1958 publication. Registry key `kaplanmeier1958`.
- Aalen and Johansen (1978), *Scandinavian Journal of Statistics* 5(3), 141-150.
  [Published scan](https://gwern.net/doc/statistics/survival-analysis/1978-aalen.pdf),
  printed pages 141-143, sections 1-3, inspected. The multistate formulation
  retains transitions and counts under observation. Its archival identifier is
  [the JSTOR stable record](https://www.jstor.org/stable/4615704). The guessed identifier
  `10.2307/4615704` was not found by the DOI resolver or the official
  Crossref API in a bounded direct read. A JSTOR stable number does not supply
  an unverified DOI. The registry therefore records `doi: null` and the stable
  archival URL. Registry key `aalenjohansen1978`.

## Local construction and interpretation

The observation limit is fixed by design. An exit at the limit is observed;
a later exit contributes only to the censored record. Complete-window curves
continue to use complete records. Cause-specific losses and fixations remain
biological outcomes in the same cohort. The short-record consistency check is
deterministic and does not add an independent empirical dataset or fit a
survival estimator. State-dependent dropout or imperfect detection would need
a separate observation law before biological inference.

The RG cycle comparison holds the survival law and event clock fixed while
varying when unresolved composition is reconstructed. Its signed-operator
decomposition and retained numerical controls distinguish exactness at a
chosen lag from validity of iterated single-step dynamics. The construction concerns
the finite declared partition and supplies no identification of a
physical Markov blanket or evolutionary individual.
