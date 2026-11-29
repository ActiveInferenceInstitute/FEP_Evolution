# Primary scholarship for the evolutionary synthesis

This note records the primary sources that ground the manuscript's selection, inheritance, cue-value, social and ecological claims, with their placement in the Introduction and Discussion. Bibliographic records were checked against publisher pages and publisher-deposited Crossref metadata. Full author lists are supplied; initials retained in published names are not silently expanded.

The most useful expansion connects distinct questions: what selection changes, what inheritance preserves, when environmental information improves lineage growth, and when interactions change the appropriate reproductive accounting. These papers support explicit biological assumptions. They do not establish that evolution universally minimizes free energy. The current manuscript's native GNN posterior/action execution and its synthetic biological examples remain separate from empirical validation.

## 1. Selection as information: Frank (2012)

Suggested registry key: `frank2012`.

**Citation:** Steven A. Frank. 2012. “Natural selection. V. How to read the fundamental equations of evolutionary change in terms of information theory.” *Journal of Evolutionary Biology* **25**(12): 2377–2396. DOI: [10.1111/jeb.12010](https://doi.org/10.1111/jeb.12010).

**Inspected:** [Publisher full text](https://onlinelibrary.wiley.com/doi/full/10.1111/jeb.12010), especially “Character coordinates and total evolutionary change,” equation 26 onward, and Appendices A–B. Access: `full_text`. Although journal-labeled Review, the article explicitly presents its Jeffreys-divergence derivation as a new contribution; cite that argument directly rather than treating the paper as primary evidence for every reviewed result.

**Supported claim:** Selection's contribution to change in mean log fitness can be expressed through the Jeffreys divergence. Fisher information is a small-change limit. The accounting isolates frequency change from changes in character coordinates and fitness assignments.

**Limit:** The nonnegative selection component supplies no general monotonicity theorem for total evolutionary change. Do not identify Jeffreys divergence, cue mutual information, and variational free energy as interchangeable quantities.

**Placement:** Introduction after Harper; discussion's reproductive-bridge paragraph. Explain what the information quantity measures before drawing an inference analogy.

## 2. Recursive accounting and group structure: Price (1972)

Suggested registry key: `price1972`.

**Citation:** George R. Price. 1972. “Extension of covariance selection mathematics.” *Annals of Human Genetics* **35**(4): 485–490. DOI: [10.1111/j.1469-1809.1957.tb01874.x](https://doi.org/10.1111/j.1469-1809.1957.tb01874.x). The DOI's year component is correct as an identifier; the publication year is the one in the citation, confirmed by publisher metadata and the original printed header.

**Inspected:** [Primary article scan in Lee Altenberg's research library](https://dynamics.org/~altenber/LIBRARY/REPRINTS/Price_extension_AnnHumGenetLond.1972.pdf), pp. 486–489, the appendix equations; [publisher record](https://onlinelibrary.wiley.com/doi/10.1111/j.1469-1809.1957.tb01874.x). Access: `full_text` through the researcher-hosted scan.

**Supported claim:** Successive weighted-mean partitions separate between-group differences in mean reproduction from within-group change. The identity itself does not assume a particular hereditary mechanism.

**Limit:** The illustrated group model uses isolated groups, no migration, and nonoverlapping generations. A covariance partition alone does not identify causal group adaptation or establish autonomous group-level dynamics. Those are additional modeling and empirical questions.

**Placement:** Introduction's selection/inheritance paragraph; discussion of aggregation. Distinguish recursive accounting from dynamical closure rather than describing any grouping as a new evolutionary individual.

## 3. Social reproduction changes the accounting: Hamilton (1964)

Suggested registry key: `hamilton1964`.

**Citation:** W. D. Hamilton. 1964. “The genetical evolution of social behaviour. I.” *Journal of Theoretical Biology* **7**(1): 1–16. DOI: [10.1016/0022-5193(64)90038-4](https://doi.org/10.1016/0022-5193(64)90038-4).

**Inspected:** [University of Vermont-hosted original article](https://pdodds.w3.uvm.edu/files/papers/others/everything/hamilton1964a.pdf), especially pp. 7–8 and 13–16; [publisher abstract and metadata](https://www.sciencedirect.com/science/article/pii/0022519364900384). Access: `full_text` through an institutional scan.

**Supported claim:** Under a specified genetic/social model, the effects an individual causes in relatives' reproduction enter inclusive-fitness accounting with relationship weights. Reproduction cannot generally be treated as an isolated individual's payoff when social effects matter.

**Limit:** Hamilton explicitly qualifies maximization by model conditions, distinguishes the beneficial-effect case from harmful effects that may overshoot, and discusses restrictions of competitive-effect approximations. This source does not establish a universal scalar optimizer for social evolution.

**Placement:** Discussion of ecological interactions and inheritance. Use it to motivate an explicit interaction/assortment/reproduction model, not to retrofit inclusive fitness onto the present independent-agent bridge.

## 4. Cue value under multiplicative growth: Donaldson-Matasci et al. (2010)

Suggested registry key: `donaldson2010`.

**Citation:** Matina C. Donaldson-Matasci, Carl T. Bergstrom, and Michael Lachmann. 2010. “The fitness value of information.” *Oikos* **119**(2): 219–230. DOI: [10.1111/j.1600-0706.2009.17781.x](https://doi.org/10.1111/j.1600-0706.2009.17781.x).

**Inspected:** [Lachmann's Santa Fe Institute-hosted published PDF](https://sites.santafe.edu/~lachmann/publications/2010_Donaldson-Matasci_The%20fitness%20value%20of%20information.pdf), pp. 222–228, especially equations 20–22 and Figure 4. Access: `full_text`. Printed year and Crossref issue agree with the citation year despite an earlier year in the DOI and copyright notice.

**Supported claim:** In the studied uncertain-environment setting, cue value is the improvement in optimal long-term growth. Mutual information can equal that improvement under appropriate strategy/fitness conditions and provides an upper bound for the constrained strategies analyzed.

**Limit:** This concerns optimal strategy comparisons under the paper's environmental and reproductive assumptions. It does not imply that any informative action improves reproduction, that information acquisition has no costs, or that a finite controller reaches the optimum.

**Placement:** Discussion's cue/action/reproductive-cost paragraph and prospective tests. Pair this result with Rivoire and Leibler's different information structure to avoid making the bound universal.

## 5. Individual signals, inheritance, and extinction: Rivoire and Leibler (2011)

Suggested registry key: `rivoire2011`.

**Citation:** Olivier Rivoire and Stanislas Leibler. 2011. “The Value of Information for Populations in Varying Environments.” *Journal of Statistical Physics* **142**(6): 1124–1166. DOI: [10.1007/s10955-011-0166-2](https://doi.org/10.1007/s10955-011-0166-2).

**Inspected:** [Author preprint full text](https://arxiv.org/html/1010.5092), Sections II–VII and Appendix A; [publisher metadata/abstract](https://link.springer.com/article/10.1007/s10955-011-0166-2). Access: `full_text` for the author preprint; the publisher page offers a subscription preview. Journal metadata were checked independently.

**Supported claim:** The model separates inherited information and environmental cues. Relaxing memorylessness, common signals, or exclusive adaptation changes information-value formulas. Independent sensor stochasticity can invalidate the common-signal mutual-information bound. Expected population dynamics also omit discrete extinction events.

**Limit:** Population growth, survival conditioning, and the information available across individuals require explicit assumptions. Population-level information use need not imply each organism executes Bayesian inference. The present finite controller is not a replication of this branching-process theory.

**Placement:** Discussion's demographic limits and prospective sampling design. Specify whether cues/noise are shared among organisms, individually sampled, or inherited before interpreting an information advantage.

## 6. Ecological inheritance through explicit resource dynamics: Laland et al. (1999)

Suggested registry key: `laland1999`.

**Citation:** Kevin N. Laland, F. John Odling-Smee, and Marcus W. Feldman. 1999. “Evolutionary consequences of niche construction and their implications for ecology.” *Proceedings of the National Academy of Sciences of the United States of America* **96**(18): 10242–10247. DOI: [10.1073/pnas.96.18.10242](https://doi.org/10.1073/pnas.96.18.10242).

**Inspected:** [PMC primary full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC17873/), “The Model,” resource recursion (equation 1), results, and discussion. Access: `full_text`. All authors appear above; the article metadata use initials.

**Supported claim:** In a multilocus model, a niche-construction locus changes a resource that affects selection on another locus. Resource renewal/depletion and prior resource state create ecological feedback beyond transmission of an allele alone; equilibria and response timing can change.

**Limit:** The authors explicitly describe a simplified isolated, randomly mating diploid population and a resource law chosen partly for analytical convenience. They do not model full population-density ecology. This is a theoretical mechanism, not evidence that the manuscript implements ecological inheritance.

**Placement:** Discussion's inheritance/ecology limits, with a concrete future extension: include inherited environmental state and its update law, then test whether aggregation discards relevant memory.

## 7. An empirical alternative to cue-driven control: Acar et al. (2008)

Suggested registry key: `acar2008`.

**Citation:** Murat Acar, Jerome T. Mettetal, and Alexander van Oudenaarden. 2008. “Stochastic switching as a survival strategy in fluctuating environments.” *Nature Genetics* **40**(4): 471–475. DOI: [10.1038/ng.110](https://doi.org/10.1038/ng.110).

**Inspected:** [Acar lab's published PDF](https://www.acarlab.yale.edu/files/2011/11/2008_NATURE_GENETICS.pdf), pp. 472–474, Figures 2–4 and Methods; [publisher record](https://www.nature.com/articles/ng.110); [PubMed](https://pubmed.ncbi.nlm.nih.gov/18362885/). Access: `full_text` via direct retrieval and PDF text extraction; the web reader failed on the author PDF. Supplementary material was not inspected.

**Supported claim:** An engineered yeast network allowed experimentally tuned phenotype-switching rates. Measured growth comparisons under distinct environmental schedules favored different switching strategies. Stochastic diversification supplies a biological comparator to cue-dependent control.

**Limit:** This is an engineered system and a growth-rate comparison, not direct validation of active inference or universal evolution of optimal switching. Figure 4's population-number ratios are calculated from growth histories; avoid presenting them as direct mixed-population competition counts.

**Placement:** Prospective biological tests. Add a stochastic-switching comparator and vary environmental persistence as well as cue reliability; retain the distinction between external empirical motivation and current synthetic results.

## Integration priorities

Use Frank, Donaldson-Matasci, and Rivoire/Leibler together to distinguish information embodied in selection, information carried by cues, and information used by a modeled controller. Price and Hamilton clarify why the inherited carrier, social recipients, and descendant mapping must be defined. Laland supplies a specific environmental-memory mechanism; Acar supplies an empirical comparator for a future study. These are interpretation constraints, not numerical results.

The narrative states the limits of each source and pairs them with constructive explanations of the mechanisms rather than a disconnected list of cautions. No citation here licenses empirical claims for the synthetic biological suite or turns native posterior/action execution into proof of a universal physical FEP.

## Verification scope

Each record has an exact Crossref identity (DOI, title, authors, year, volume, issue and pages), an inspected primary passage, an access designation recorded in the registry and a concrete claim boundary. The DOI metadata check is a bibliographic check, not independent reproduction of any paper's mathematical or experimental results, and repository access labels are not treated as proof of present access.
