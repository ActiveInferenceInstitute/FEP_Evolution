## Lande–Arnold selection gradients and the inherited response

The quantitative-genetic mechanism separates a phenotypic selection association from inherited response. The model supplies breeding values, environmental deviations, reproduction, and transmission rather than inferring genetic covariance from a phenotypic differential. FEP-related phenotypes can enter such a mechanism only after their inheritance is specified. The Gaussian constructions below recover conventional single-generation relations under assumptions that are stronger than a descriptive regression alone.

The analytical target in these constructions is the separation of population accounting, inherited response, and the inference mechanisms that can supply a reproductive phenotype. We first specify the classical carrier and reproduction/transmission law, then identify the extra conditions needed to recover the corresponding FEP or active-inference description. The numerical biological suite instantiates supplied laws to check recovery; it does not estimate genetic or environmental components from an empirical phenotype sample.

The biological suite makes carrier and inheritance choices explicit rather than renaming a probability vector a genotype. Each setting is a synthetic mechanistic benchmark, with declared trait units and a distinct reproductive law. Lande's quantitative-genetic framework supplies historical context for multivariate response [@lande1979], while Lande and Arnold derive the distinction between a phenotypic selection differential and inherited response under additional genetic assumptions [@lande1983]. Neither citation supplies empirical genetic covariance for these examples.

### Price covariance and the inherited quantitative-trait response

The optional quantitative-genetic response uses a supplied additive genetic covariance {{sym.genetic_covariance}} and relative-fitness gradient {{sym.gradient}}. It predicts the change in mean breeding value; the phenotypic mean changes by the same amount only when the mean environmental contribution is unchanged between censuses:

{{eq.genetics}}

This prediction requires an appropriate inheritance model. Phenotypic covariance alone cannot identify its additive genetic counterpart. Lande and Arnold's distinction between measuring within-generation selection and predicting inherited response motivates the explicit genetic assumptions used here [@lande1983].

With unbiased mean transmission of additive breeding values, the Price identity gives the Robertson selection covariance [@robertson1966]:

{{eq.genetic_price}}

To connect that accounting to a breeder prediction, suppose phenotype is additive breeding value plus an uncorrelated environmental contribution. Write relative fitness as a linear trait projection plus a residual:

{{eq.breeder_conditions}}

The genetic response becomes {{sym.genetic_covariance}} times {{sym.gradient}} only when the residual covariance with breeding value vanishes. Orthogonality of a least-squares residual to phenotype alone does not establish that condition. A nonsingular {{sym.phenotypic_covariance}} permits a descriptive gradient from the phenotypic differential; it does not identify inheritance. Robertson's discussion of genetic and phenotypic regressions motivates this distinction [@robertson1966]. The Gaussian settings below supply sufficient assumptions for exact single-generation responses rather than treating the breeder equation as a universal closure.

The regression normal equations use the same census and trait coordinates for the phenotypic differential and covariance. With nonsingular phenotypic covariance the gradient is unique. Slopes that differ by a null-variance contrast give the same fitted relative fitness. Given {{sym.genetic_covariance}} and the stated response closure, the product of {{sym.genetic_covariance}} and {{sym.gradient}} is invariant to the choice of least-squares solution when {{sym.phenotypic_covariance}} is singular. Because {{sym.phenotypic_covariance}} is the sum of the positive-semidefinite matrices {{sym.genetic_covariance}} and {{sym.environmental_covariance}}, a trait contrast with zero phenotypic variance also has zero additive genetic variance, so {{sym.genetic_covariance}} maps it to zero. Every solution of the normal equations therefore gives the same product of {{sym.genetic_covariance}} and {{sym.gradient}}; only the gradient itself then needs a convention, such as the minimum-norm Moore–Penrose solution. This is uniqueness of the product for a supplied {{sym.genetic_covariance}}. Phenotype and fitness data alone need not identify {{sym.genetic_covariance}}, the residual covariance, or transmission bias. Unmeasured causes of fitness can compromise a breeder-equation prediction in observational data, and the additive covariance between trait and relative fitness supplies a direct comparison with the response inferred from the phenotypic regression [@morrissey2010]. For genetic response, a sufficient condition is that the conditional mean of breeding value given phenotype is linear, with slope given by additive covariance times the Moore–Penrose pseudoinverse of phenotypic covariance on the occupied trait subspace, which is the ordinary inverse in the nonsingular case. The conditional mean of relative fitness given phenotype and breeding value must also depend only on phenotype. Iterated expectation then gives the additive-covariance response in equation {{eqref.genetics}}. The independent Gaussian genetic and environmental components below supply the linear conditional mean. The chosen fitness functions depend on expressed phenotype, supplying the other condition.

This distinction also sets the measurement design. Longitudinal phenotype and reproductive records estimate within-generation associations. Breeding-value information and a transmission model are needed to predict inherited response [@lande1983]. If nutrition or another environmental cause affects the trait and reproduction, a phenotypic gradient can mix that common cause with selection [@rausher1992]. In the Gaussian benchmarks the genetic and environmental components are generated separately and the fitness law is known. In a measured population, joint modeling of phenotype and reproductive output with a justified pedigree, genomic or breeding design can estimate their additive genetic covariance while accounting for shared environmental effects [@morrissey2012soay].

### A reaction norm as a joint inherited trait

Treat the same trait measured under {{reference.via1985reaction.environments}} specified environments as {{reference.via1985reaction.environments}} coordinates of a breeding value, with the additive covariance measured across those environments [@via1985reaction]. Define the census and the habitat contributions before estimating a gradient. Equal quotas from habitats and pooling by realized output give different relative fitness whenever habitat productivity differs. The joint gradient is defined under the chosen reproductive pooling rule. Expression in an environment can evolve through its genetic covariance with expression in another.

Under unbiased mean transmission, suppose the residual from projecting relative fitness onto the joint phenotype is uncorrelated with breeding value. Then the single-generation response is the multivariate breeder relation on the reaction-norm coordinates. Any contrast in the null space of the additive covariance has zero inherited response under that closure.

{{eq.reaction_norm_response}}

The covariance concerns inherited values of the paired coordinates for the same genetic carrier. Estimating it from a split-family design requires related individuals allocated across environments, plus a sampling and environmental model appropriate to that pedigree. Repeated measurements on the same individual can identify its cue response within the range observed. Assigning that variation to a transmitted parameter also requires relatedness or parent–offspring data. For a controller test, score candidate policy models on held-out cue schedules before evaluating their predicted reproductive consequences across environments. A pedigree-based mixed model gives a practical route to estimating such covariances in natural populations [@wilson2010]. Uncertainty in the estimated covariance should be propagated to the predicted response.

### Gaussian stabilizing selection on flowering time

The flowering-time setting describes flowering date in days. An additive normal breeding value and an independent normal environmental deviation yield a normally distributed phenotype. Reproduction favors an explicitly supplied optimum through a Gaussian weight. Unbiased inheritance identifies offspring mean breeding value with that of the selected parents, and the next environmental contribution retains its original mean.

{{eq.phenology_response}}

The configured mean and optimum are {{bio.config.phenology.mean}} and {{bio.config.phenology.optimum}} days; phenotypic variance is {{bio.config.phenology.phenotypic_variance}} days squared, narrow-sense heritability is {{bio.config.phenology.heritability}}, and squared selection width is {{bio.config.phenology.selection_width_squared}} days squared. Completing the Gaussian square gives the population gradient in Equation {{eqref.phenology_response}}. Evaluating the slope of log fitness only at the original mean would omit phenotypic variance from its denominator and gives a different response under appreciable selection.

Etterson and Shaw's study of genetic constraints under projected climate conditions provides biological context for why genetic covariance matters [@etterson2001]. Franks and colleagues' resurrection comparison supplies a flowering-time setting in which evolutionary change can be investigated [@franks2007]. These studies motivate candidate measurements, not the numerical values above. The benchmark is a single generation with fixed supplied covariance; it does not extrapolate unchanged variance through selection, recombination, or a moving climate optimum.

### Correlated foraging and reproductive allocation

The correlated-trait setting uses standardized foraging-investment and reproductive-allocation traits. Additive breeding values and environmental deviations are independent multivariate normal vectors, with separately supplied positive-semidefinite covariance matrices. Exponential directional reproductive weighting tilts the joint normal distribution. Its mean shift can therefore be computed exactly:

{{eq.exponential_response}}

The supplied gradient is {{bio.config.life_history.beta}} per standardized trait unit. An off-diagonal genetic covariance changes the response of a trait even when its own direct gradient is zero. A diagonal-genetic-covariance comparison preserves the marginal genetic variances and the applied gradient while removing genetic correlation. Lande's life-history analysis provides context for studying reproductive allocation through genetic covariance [@lande1982]. The synthetic matrix is a model assumption, not an estimate of a species or a consequence of an EFE objective.

This normal exponential-tilt construction is distinct from a globally linear positive fitness function. Normal phenotypes have unbounded support, so an arbitrary nonconstant linear fitness rule would become negative somewhere. The positive exponential model avoids that inconsistency and supplies an exact response under the stated distributional assumptions.

### Finite cohorts, paired covariance interventions, weight diagnostics, and display rule

The quantitative-trait studies draw breeding values and independent environmental deviations for every parent. A finite cohort's normalized reproductive weights select parents with replacement; offspring copy the selected parent's breeding value and receive a fresh independent environmental deviation. This explicit transmission experiment is clonal at the breeding-value level. It demonstrates unbiased mean transmission without asserting a diploid meiosis, recombination model, or preservation of genetic variance over repeated generations. The Gaussian formulas remain infinite-population single-generation references; self-normalized finite-cohort weighting can differ from those references.

Full-covariance and diagonal-control trait arms share standard-normal draws, offspring-selection uniforms, and fresh environmental deviations within replicate. Their difference therefore has a declared paired sampling design.

Reciprocal sums of squared parental reproductive probabilities diagnose weight concentration.

The individual-level flowering and breeding-value views use the first predeclared replicate, rather than selecting an especially clear realization or pooling individuals across independent populations. Complete ensemble settings and summaries are retained in Supplemental material: Replicated biological populations and ecological contrasts.

These constructions define which part of the response is inherited and which environmental component is regenerated. A biological extension would need pedigree, genomic, breeding, or equivalent transmission information together with environmental measurements. An association between an inference parameter and reproduction could motivate such measurements, but would not by itself establish additive inheritance or justify carrying a fixed covariance through successive generations.
