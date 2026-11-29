# Evolutionary bridges and their limits

This note separates a mathematical example specified here from
primary-source claims. It does not derive the repository's reproductive weights
from physical free energy. Access qualifications for each source are in the
central registry.

## A declared multiplicative model

Suppose a lineage abundance obeys `N[t+1] = R[t] N[t]`, with positive IID
multipliers, finite `E[R]`, and finite `E[abs(log R)]`. There is no density
regulation, demographic extinction, migration, or changing strategy in this
example. Then the strong law applied to the log increments gives almost-sure
long-run log growth `E[log R]`, hence geometric growth factor `exp(E[log R])`.
Independence also gives `E[N[t]] = N[0] E[R]^t`. These describe different
quantities: typical time growth and ensemble mean abundance. Jensen's inequality
gives `exp(E[log R]) <= E[R]`. These are consequences of the declared model,
not a universal definition of biological fitness.

For an independently calculated binary-outcome example, equiprobable multipliers
`0.5` and `2` have arithmetic mean `1.25` but geometric factor `1`. Constant
multiplier `1.1` has equal means `1.1`. Thus ranking mean abundance differs from
ranking typical long-run growth. This is an illustrative calculation, not an
experimental result. Zeros, correlations, demographic randomness, population
regulation, and structured inheritance require their own analysis; particularly,
zero multipliers violate the stated log-integrability assumption.

Kelly distinguishes expected capital from almost-sure exponential capital growth
in a repeated betting model; pp. 919–920 introduce fractional betting and the
log-growth objective. That supplies a useful mathematical analogy, not a proof
about reproduction. The inspected copy is an institutional reproduction marked
as permitted by AT&T; journal identity is separately verified from publisher
metadata: *Bell System Technical Journal* 35(4), 917–926 (1956),
[DOI 10.1002/j.1538-7305.1956.tb03809.x](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x).
[Inspected primary text](https://homepage.sns.it/marmi/esameIUE/kelly.pdf).

## Kinds of reproductive variation

Gillespie explicitly distinguishes variation among individuals within a
generation from environmental variation between generations. His haploid model
starts with independent offspring variables and uses a diffusion approximation;
fixing population size approximates density regulation. In this setting,
lower within-generation variance can be favored, with selection strength
inversely dependent on population size. This differs from the temporal
multiplicative example above: neither a universal variance penalty nor a
population-independent geometric-fitness rule follows. See pp. 601–605 of the
institutionally hosted scan of the published article, *Genetics* 76(3), 601–606
(1974), [DOI 10.1093/genetics/76.3.601](https://doi.org/10.1093/genetics/76.3.601).
The year in the host filename differs from the printed publication date.
[Inspected primary text](https://www.zoology.ubc.ca/let/pdfs/Gillespie1973.pdf).

## Physical identification versus controller construction

Biehl, Pollock, and Kanai provide counterexamples to steps of specific original
FEP derivations and distinguish dynamical and statistical blanket requirements.
Their overview explicitly excludes approaches that assume a free-energy
minimizing agent in advance from the scope of these technical objections.
Consequently, specifying a finite controller's objective does not establish that
arbitrary physical dynamics implement it; equally, these objections do not
invalidate that constructed controller. The appropriate claim here is conditional
implementation, without certification of physical blankets or emergent Bayesian
inference. This is a bounded critique, not a refutation of every later FEP
formulation. Inspected version: publisher `v2` PDF, overview and argument map,
*Entropy* 23(3), 293 (2021),
[DOI 10.3390/e23030293](https://doi.org/10.3390/e23030293).
[Inspected primary text](https://mdpi-res.com/d_attachment/entropy/entropy-23-00293/article_deploy/entropy-23-00293-v2.pdf).

## Evidence and use

Registry keys are `kelly1956`, `gillespie1974`, and `biehl2021`. Access qualifications are recorded in the central registry; publisher-deposited
Crossref responses establish identity only. Full-text access
means the identified primary text was available and relevant passages inspected;
it does not imply independent proof-checking of every theorem in each article.
The Kelly URL failed in the web reader but succeeded as a direct PDF download;
no browser failure was treated as successful full-text access.
