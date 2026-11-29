# Introduction to inference and evolution across biological scales

Behavior and inference operate within a lifetime. Evolutionary change accumulates across generations through which individuals contribute descendants, what they transmit, and the environments their descendants encounter. A full account of adaptation has to connect these timescales. Active inference describes how an agent estimates hidden states and selects actions under a generative model, and the free energy principle extends the same variational description to self-organizing systems [@friston2010] [@friston2013life]. Several lines of work apply these ideas to evolution. Normalized selection and Bayesian conditioning share an operator, which supports a reading of natural selection as Bayesian inference [@harper2010] [@campbell2016], and the reading has been extended to particle filters, hierarchical populations and learning-theoretic accounts of evolvability [@czegel2022] [@czegel2019multilevel] [@watson2016evolutionlearn]. A variational synthesis formulates adaptive fitness as a path integral of phenotypic fitness, so that phenotypic dynamics are read as inference and slower phylogenetic dynamics as learning [@friston2023]. Variational treatments of niche construction and of organism–niche dynamics address ecological inheritance [@constant2018] [@bruineberg2018] [@ramstead2019variational], and variational neuroethology combines the free energy principle with Tinbergen's research questions [@ramstead2018schrodinger].

Existing proposals mostly argue by analogy, derive a result at a single scale, or simulate an agent in a supplied world, and the links among inference within a lifetime, reproduction, transmission and the environment of descendants are seldom checked against the classical laws that already govern each step. The analogies have stated limits. The Bayesian reading needs an explicit likelihood interpretation of the reproductive weights [@harper2010]. A technical critique reports counterexamples to an original free energy lemma and concludes that its interpretation as Bayesian inference is not sufficiently justified [@biehl2021]. An analysis of weakly coupled linear stochastic systems found that the Markov blanket condition and the restrictions on solenoidal flow hold only for a narrow range of parameters [@aguilera2022particular]. A Markov blanket can serve as a device within a model or as a claim about the boundaries of real systems [@bruineberg2022], and the epistemic status of the principle as a first principle in the life sciences has been examined [@colombo2021first]. A published comment argues that the linear-system results are accurate but do not undermine the principle [@ramstead2022notes]. Statistical-physics readings of evolution define a free fitness that increases toward a stationary distribution [@sella2005] [@barton2009], and a proposed thermodynamic bound on self-replication [@england2013] has been challenged [@kolchinsky2024].

This monograph checks the links in finite, fully specified models. A generative controller infers hidden states and chooses actions in a stochastic environment, a separate reproduction law maps realized actions and environmental states to descendant contributions, and a transmission law determines what descendants inherit. For each classical law that governs a step, the monograph states what the law asserts, what must be specified before an inference model can be compared with it, and whether the classical result is recovered. The contribution is a set of conditions under which each link holds, counterexamples where it fails, and the observations and interventions that would distinguish competing explanations. Selected identities are machine-checked [@fepformal2026].

The monograph does not claim that populations or lineages infer, that fitness equals free energy, that the finite kernels describe a physical Markov blanket or a renormalization group flow, or that any result predicts a natural population. The evidence is analytical and synthetic, with a single exception: a held-out comparison of descriptive leaving rules on public mouse patch-foraging records [@webb2025records], which does not test inheritance, reproduction or fitness. Each recovery and each counterexample concerns the declared finite model.

What a test measures depends on what is counted. A harvested population can appear to mature earlier because older individuals were removed, because those remaining developed differently, or because descendants inherited a tendency to mature earlier. These explanations can fit the same population snapshot and make different predictions for the next generation. A decade-long guppy harvest experiment addressed this ambiguity by following mixed-age populations and rearing descendants in common conditions for {{reference.diazpauli2026harvest.generations}} generations. During the first harvest phase, second-generation common-garden fish from populations harvested for large individuals had a higher probability of maturing at a given size than fish from populations harvested for small individuals. That contrast disappeared in the second harvest phase. First-brood fecundity showed no difference among harvest regimes in common conditions, while lifetime fecundity declined between the first and second harvest phases, most strongly under harvest of small individuals [@diazpauli2026harvest]. A census of mature fish, a first-brood count, and a lifetime reproductive record therefore test different explanations of change, and second-generation rearing alone does not exclude plasticity transmitted across generations. The design shows why a **census** must specify which individuals or lineages are counted, when they are counted, and how later observations are linked to earlier ones. Tinbergen's distinction among mechanism, development, survival value, and evolutionary history makes the same point for explanations of behavior [@tinbergen1963ethology].

## From classical biological laws to multiscale generative models

### Classical models make biological assumptions testable

Systems biology relates interactions among components to measurements at the level of the whole system [@bertalanffy1950] [@kitano2002]. Waddington linked development and evolution, and Kauffman studied how local regulatory rules can generate collective organization [@waddington1942] [@kauffman1969]. Classical models already describe biological change in several forms. Fixed survival and fertility rates give a linear projection of expected age-class counts [@leslie1945]. Predator–prey interactions and mass-action kinetics can yield nonlinear dynamics [@volterra1926interactions] [@horn1972]. Stochastic reaction models describe fluctuations in individual events, while experiments on gene expression and cell fate give observations against which such accounts can be tested [@gillespie1977] [@elowitz2002noise] [@maamar2007]. The appropriate level of detail depends on the prediction [@levins1966modelbuilding]. A tractable classical result gives a baseline whose conditions can be rechecked after adding a mechanism or changing the measurement scale.

### How well learned predictors transfer depends on what is held out

Deep learning can use measurements of many features to predict the response to a held-out treatment. A compositional perturbation autoencoder, for example, combines representations of cellular context and treatment to predict expression under selected unseen combinations [@lotfollahi2023compositional]. In single-cell benchmarks, model ranking depends on whether the study holds out a treatment, a treatment combination, or a cell type, and whether the score targets baseline expression, the response, or its distribution [@perturbationbenchmark2026]. Simple linear baselines performed as well as or better than the neural models evaluated in other benchmarks [@ahlmanneltze2025baselines]. The design should hold out observations at the level at which the model is intended to generalize and score the response the biological claim concerns.

A snapshot of cell states can arise from several combinations of state change, proliferation, and loss [@weinreb2018snapshot]. Recording which cells share an ancestor supplies another constraint. In mouse hematopoiesis, measurements that combined lineage and transcriptional state revealed biases in later cell fates that expression snapshots alone missed [@weinreb2020lineage]. Naturally occurring somatic epimutations have also been used to distinguish clonal identity from differentiation state in mouse and human blood [@scherer2025epimutations]. These studies show how independent measurements of cell descent can test an interpretation of a learned state.

### Generative models connect those predictions to mechanism and scale

A generative process specifies how a biological state changes and how its changes produce measurements. Here, it also specifies how actions affect survival, reproduction, and the states encountered by descendants. Classical laws govern particular transitions or emerge under stated restrictions on the extended process. Learned models can supply a component where their prediction has been tested against the intended observations or interventions. Active inference describes how a controller estimates hidden states and selects actions. Renormalization then asks whether a simpler description preserves a specified prediction at a chosen resolution and clock. Fields argues that the free energy principle joins the languages of physics and psychology, because the connection between those languages "does not rely on a bridge law, but rather on the common use of the formalism of standard, Kolmogorov probability theory" [@fields2026unity]. This monograph likewise states its links in a single probability formalism. Finite probability kernels carry selection, inference and control, so each link is an identity, a recovery or a counterexample that can be checked, with selected identities machine-checked. Where levels differ, the aggregation, lift and readout between them are declared maps and not assumed equivalences. It does not adopt Fields's quantum-information starting point, and its claims are classical and finite. \autoref{fig:introduction-paradigms} traces {{introduction.paradigms}} uses of the same measurements.

![A comparison of {{introduction.paradigms}} ways to connect biological measurements to a forecast. Green marks the classical reference projection, blue marks learned prediction from measurements, and red marks the physical pathway from states and actions to census outcomes. Each panel identifies a check appropriate to its prediction.](figures/introduction-paradigms.pdf){#fig:introduction-paradigms}

### Each setting keeps its title and order through every part of the monograph

The Introduction, Methods, Results, and Discussion give each of the {{domains.count}} settings the same second-level position, so that a reader can follow a classical law through every part under a shared title. The graphical concordances group the settings into **\hyperlink{front:populations}{Population composition}** for Price accounting, Wright–Fisher sampling, and the Lande–Arnold response, **\hyperlink{front:inference}{Behavior and adaptation}** for Bayesian conditioning, Kelly–Cohen growth, and filtering with learning, and **\hyperlink{front:systems}{Scale and representation}** for Moran coarse-graining, ecological inheritance, and operator models. In each part the setting is treated in the same order. Methods specify the biological, behavioral, and observation processes, Results derive recovery conditions, give counterexamples, and test selected constructions in synthetic settings, and Discussion identifies measurements and interventions that could distinguish competing explanations. Each subsection states what its setting shows and what it leaves untested.

## Bayesian conditioning, reproductive selection, and variational free energy

### Selection and conditioning share an operator, and free energy bounds evidence

Bayes' rule renormalizes prior weights by the likelihood of an observation. Replicator selection renormalizes type frequencies by reproductive weights, and the operations coincide when the expected weights on occupied types are proportional to the likelihood of a common observation with positive evidence [@harper2010] [@frank2012]. The correspondence has close predecessors. Replicator populations and particle filters share computational structure, and Bayesian update has been mapped to replicator dynamics at several levels of description, including hierarchical populations under multilevel selection [@czegel2022] [@czegel2019multilevel]. With likelihood-proportional fitness, selection followed by mutation matches the prediction recursion of a hidden Markov model [@akyildiz2017], and a continuous-time correspondence links replicator–mutator dynamics to nonlinear filtering [@pathiraja2025]. Other information-theoretic readings treat Fisher information as the intrinsic metric of selection [@frank2009fisher] and track relative entropy under replicator dynamics [@baez2016relative]. How a prior could be shaped by selection has been examined in an evolutionary simulation of inherited priors [@ramirez2017].

On the controller side, variational free energy bounds negative log evidence for a fixed observation with positive evidence and reaches the bound when the recognition law equals the posterior [@friston2010]. Early formulations treated action as inference under a generative model [@friston2009active]. Expected free energy later scored prospective policies using predictions, preferences, and an epistemic information term [@friston2015epistemic] [@friston2017] [@dacosta2020] [@millidge2021], and a recent derivation locates the entropy terms that distinguish this objective from related forms of planning-as-inference [@nuijten2026active]. Extending the principle to physical and biological claims requires its own assumptions. Here a particular discrete controller is paired with an externally specified reproductive law that carries the consequences of action to descendants.

### A Bayesian reading must name the event and estimate its likelihood independently

The proportionality between reproductive weights and likelihoods has limited empirical content on its own. Any bounded nonnegative weight vector with positive prior mean can be rescaled into the likelihood of an invented binary observation that reproduces the selection update. A testable version names the event in advance, estimates its likelihood independently, and checks the update on a different cohort. The ancestral distribution is reweighted by reproductive contributions, whereas the controller's posterior concerns the hidden causes of a cue. These are distributions over different quantities, and a link exists only where the biological model supplies the likelihood correspondence.

### Does a cue-conditioned policy change selection at fixed policy scores?

The later sections ask whether a separately specified cue-conditioned policy, passed through world, reproduction and transmission laws, changes selection at fixed policy scores. Exact finite examples in this setting identify the census, observation design, and unresolved state on which each forecast depends. Whether mechanisms that agree on an observable record can still disagree about inherited composition or later loss is taken up in the ecological and coarse-graining settings.

## Price accounting for reproductive selection and trait transmission

### The Price equation partitions change into selection and transmission

Lewontin's account of selection distinguishes population variation, differential representation in future generations, and parent–offspring resemblance in contribution [@lewontin1970units]. The Price equation makes the accounting explicit. The first term measures how reproductive contribution covaries with ancestral traits, and the other measures changes from ancestors to their assigned descendants [@price1970] [@price1972] [@price1972fisher]. It is a statistical identity, and a causal reading of its terms needs substantive assumptions about causal structure [@okasha2020].

### A comparison must fix the ancestor census and the descendant assignment

In an age-structured census, reproductive value weights each stage by its expected future contribution under the stated projection [@leslie1945] [@engen2009reproductive] [@grafen2015class]. In demographic work on North Atlantic right whales, stage and sex assignments can be uncertain, so the analysis models observations and underlying life-history transitions separately [@lebreton1992marked] [@fujiwaracaswell2002projection].

A founder followed forward through successive divisions and a descendant sampled from the resulting tree generally give different probabilities to the same lineage histories [@powell1956generation] [@nozoe2017] [@genthon2023incomplete]. Missing branches change the set of histories available to either sample. A model must therefore state how ancestors and descendants are linked, how each enters the record, and which trait values are transmitted.

Linkage also changes how selection acts on a focal allele at a fixed marginal count [@lewontinkojima1960] [@bartonturelli1991]. Each mechanism needs its own specification of what is counted and which alternative histories are possible.

### Which effects of an inherited controller are selection and which are transmission?

The later sections ask which of these specifications a census must carry for the terms of the partition to be estimable. For an inherited controller, they ask which effects on descendant counts belong to the selection term and which to the transmission term. The finite examples vary the stage structure, the histories that are pooled, the sampling of lineage paths, and the linkage of alleles, and they report which estimand each change moves.

## Wright–Fisher sampling, genetic drift, and fixation in finite populations

### A Wright–Fisher transition specifies a distribution of descendant counts

A Wright–Fisher transition specifies a distribution of descendant counts. Exchangeable offspring laws can agree on expected contribution while producing different genealogies [@wright1931] [@cannings1974], and the coalescent describes the genealogy of a sample from a large haploid population as a Markov chain [@kingman1982genealogy]. Branching models describe losses of rare lineages, while diffusion models approximate fluctuations in allele frequencies [@haldane1927] [@kimura1955].

### A comparison must state the offspring law, the sampling schedule, and the inclusion rule

A Wright–Fisher comparison names the offspring law, the schedule on which counts are sampled, and the rule by which lineages enter the record, because laws with the same expected contribution can differ in their count distributions and genealogies.

A dataset restricted to lineages that eventually fix reweights earlier counts by the probability of that outcome, and a fixed deadline makes the weights depend on the time remaining [@zhao2013fixation] [@zhao2014conditioned]. Replicated field samples of fly populations at intervals of {{reference.bitter2024fluctuating.interval_min}} to {{reference.bitter2024fluctuating.interval_max}} generations showed that inferred selection can vary over comparably short intervals [@bitter2024fluctuating].

### Which differences between count laws change the forecast of fixation?

The finite examples fix the transition law, the observation schedule, and the inclusion rule separately, and ask on which of them a forecast of fixation depends. The later sections compare the expected next frequency with the full count law, condition paths on fixation, and hold the expected family size fixed while the genealogy changes.

## Lande–Arnold selection gradients and the inherited response

### Selection gradients measure phenotypic selection by regression on traits

Fisher's analysis connects resemblance among relatives to Mendelian inheritance of continuous variation [@fisher1918mendelian]. Lande and Arnold use a regression of relative fitness on measured traits to estimate selection gradients [@lande1983].

### A predicted response needs genetic covariance and a transmission model

Prediction of inherited response requires genetic covariance and a transmission model, and environmental covariance can affect the relation between the estimated gradient and those genetic quantities [@lande1979] [@rausher1992] [@heywood2005]. Reaction norms describe how trait expression varies by genotype and environment, and longitudinal observations of wild birds show how repeated records can help distinguish plasticity from inherited shifts [@via1985reaction] [@charmantier2008plasticity].

Recent studies separate stages of this inference. Fortuna and colleagues used multistate mark–recapture to estimate survival after early-life switches between residence and seasonal migration [@fortuna2026migration]. Han and colleagues used repeated observations in pedigreed male field crickets to relate age-dependent plasticity and survival selection to changes in behavioral trait correlations [@han2026plasticity]. Together they illustrate different data requirements for estimating a trait distribution, a survival contrast, and a transmissible component.

### What must an inference-sensitive trait supply for its inherited response to be predicted?

The later sections ask what an inference-sensitive trait must supply for its inherited response to be predicted. They treat a reaction norm as a joint inherited trait, add scalar and correlated traits under stabilizing selection, and examine how finite cohorts and concentrated reproduction change the readout.

## Kelly–Cohen growth and cue-driven switching in fluctuating environments

### Growth compounded over a history differs from the return in a single episode

Kelly's criterion and Cohen's seed-dormancy model distinguish growth compounded over a history from the arithmetic return in a single episode [@kelly1956] [@cohen1966] [@levins1962]. In a shared environment, the order of conditions and the population's inherited composition can influence what a cue is worth. Experiments measuring information in a transcriptional channel quantify an aspect of cue reliability [@tkacik2008]. To predict growth, the model must also supply what the population can do with the cue and the returns of those actions [@kussell2005] [@rivoire2011].

### Reactions and reproductive returns must be tested on the same environmental histories

Yeast competition experiments found that fitness in a phase depended on which phase preceded it [@abreu2024]. Earlier microbial studies changed the sequence of environments to test anticipatory responses [@tagkopoulos2008] [@mitchell2009]. In a recent individual-based simulation, behavioral buffering improved persistence during environmental change, while the resulting rate of trait evolution varied with time horizon and opportunity for niche expansion [@botero2026buffering]. These results motivate testing reactions and reproductive returns on the same environmental histories. A finite-horizon policy comparison also needs a justified link to any claim about long-run growth.

### What does acting on a cue earn, and what can measured records add?

In the switching model, the expected-free-energy and preference-only policies agree to {{switching.preference_policy_error}} because the information term does not depend on the action. The information term therefore earns no reproductive credit in that design, and the cue-use contrasts measure the value of acting on a cue under a specified payoff. Because every population result here concerns a supplied model, the switching setting also includes a held-out test on measured records: a comparison of descriptive leaving rules on public mouse patch-foraging decisions. It can show which rule predicts those decisions best. It cannot show that animals compute that rule, and it does not test inheritance, reproduction or fitness.

## Generative filtering, precision learning, and synaptic adaptation

### Filtering estimates a hidden state while learning changes the model that interprets it

Classical state-space filtering estimates a changing hidden state through noisy observations [@kalman1960filtering] [@baum1970hmm]. A learning model also specifies when observation parameters or structural connections change [@kiebel2011] [@friston2018bmr] [@friston2023].

### Mechanisms with different timescales can be separated by time-resolved inputs

These mechanisms can affect the same prediction on different timescales. Time-resolved chemotaxis experiments illustrate how this can be tested. Step and ramp inputs constrain a feedback model, and oscillating inputs test its predictions for amplitude and phase [@shimizu2010chemotaxis].

### What separates current-state filtering, observation precision, and contact changes?

The later sections ask what separates current-state filtering, observation precision, and contact changes in synthetic sequences. A biological test of structural adaptation would also use observations or interventions that distinguish changing connectivity or sensing from a changing hidden state. The synthetic sequences cross contact relocation with precision learning, so that the contrasts separate relocation from precision adaptation.

## Moran dynamics, renormalization, and the limits of coarse prediction

### Renormalization removes degrees of freedom, and the Moran example assumes no scaling flow

Renormalization studies how an effective description changes as degrees of freedom are removed and scales are compared [@wilson1983] [@polchinski1984]. Renormalization-style analyses have also been applied to measured data, where a cutoff on the eigenvalues of a covariance matrix is analogous to a momentum shell [@bradde2017pca]. Fields connects this scaling to reproduction and aggregation: systems that copy themselves or aggregate make their local environment more predictable, and, citing Friston and colleagues, he describes the resulting growth in scale as a renormalization group flow [@fields2026unity] [@friston2023]. That is a scale-free claim within a quantum-information framework. The finite Moran example here is classical and assumes no such flow. It asks what a stated aggregation preserves, and it reports where closure fails.

### A coarse description must declare the retained states, the lift, and the clock

The variational synthesis proposes a reduction to slowly varying descriptors and a grouping according to longer-timescale interactions. Its variational-fitness lemma assumes a correspondence between genotype likelihood and phenotypic-path likelihood at evolutionary steady state, a condition its authors did not examine [@friston2023]. A physical interpretation depends on the assumed dynamics and partition [@ramstead2023] [@biehl2021] [@bruineberg2022]. The finite Moran example specifies the retained counts, how a coarse preparation is represented in the finer state space, and the census interval [@moran1958] [@levin1992scale]. Strong closure means that every fine preparation with the same coarse initial law gives the same later coarse law under the declared dynamics [@buchholz1994]. When closure fails, projection methods separate the effect of unresolved initial conditions from the dependence on previous retained states [@mori1965] [@zwanzig1961] [@chorin2000].

### Which tests of predictive closure can a coarser census pass?

An aggregate recording whether each type remains may predict absorption while merging fixation and loss. A survey restricted to survivors may determine their composition while leaving the chance of survival unidentified [@darrochseneta1965]. For a shared observation with positive evidence, relative entropy splits into a term on retained states and a conditional term within those states. Under a specified lift, the conditional term gives the variational gap due to unresolved distinctions. Matching a stationary law, reproducing the next retained state, and reproducing an observation likelihood are therefore separate tests. Studies of empirical scaling in neural activity and projected memory in Hamiltonian models illustrate why the retained observable and memory mechanism need explicit descriptions [@meshulam2019] [@espanol2026memory]. The later sections ask which of these tests a given census can pass.

## Ecological inheritance and population change through shared resources

### Resource dynamics belong in the transition between censuses

Organisms can jointly change a resource, and descendants can encounter the resulting state. In that case resource dynamics belong in the transition between censuses [@volterra1926interactions] [@may1972] [@ellner2011eco]. A population genetic model of niche construction, in which resources are also renewed and depleted independently, showed that niche construction can generate selection that fixes otherwise deleterious alleles or removes polymorphisms that would otherwise be stable [@laland1999]. Variational accounts describe the coupling of organisms and niches in terms of free energy [@constant2018] [@ramstead2019variational]. Experiments in consumer–resource systems and rocky-shore communities show contexts in which effects of trait change on ecological conditions can be measured [@yoshida2003] [@longman2025]. A field experiment also found that wild guppies increased social contact after exposure to ephemeral food patches, including a test in which fish could sense food cues without consuming the food [@snijders2026resources]. This tested a behavioral response to resource conditions. Testing an inherited ecological effect would also require following the resource and reproductive outcomes beyond the behavioral observation period.

### Retained states, observation schedules, and detection models must be specified

The retained state matters at other scales as well. Regulatory switches and motifs describe specific interactions. Metabolic control may be distributed across a pathway. Genetic background and persistent regulatory states can change a response [@gardner2000toggle] [@shenorr2002] [@kacserburns1981] [@schuetz2012] [@brem2005interactions] [@blount2012] [@faigenbaumromm2025]. A multiscale model needs to identify which of those states changes the forecast of interest.

The shared-resource construction predicts distinct probabilities for fixation, loss, and continued polymorphism. Multievent capture–recapture treats ambiguous classifications and missed detections as possible survey reports generated from biological states [@pradel2005multievent]. {{paired.observers}} observers recording the same census can help calibrate the observation law. A later visit also reflects any survival or reproduction between visits. Overlap identifies cause prevalence in the calibrated independence model, and detection dependence can make several cause prevalences compatible with a single paired-record law [@lincoln1930banding] [@fienberg1972recapture] [@link2004heterogeneity] [@aleshinguendel2024identification]. Forecasts consequently need a specified observation schedule, a stated population at risk, and evidence for the detection model.

### How does a persistent resource change the joint law of resource and type counts?

The later sections ask how resource feedback, cue use, and cue alignment change the joint law of resource and type counts, and whether their effects can be separated from reproductive effects. They also ask how first loss or fixation, and the resource among survivors, depend on the observation window.

## Classical stochastic channels, operator embeddings, and measurement order

### Diagonal operators represent classical laws, and incompatible measurements depend on order

A diagonal operator can represent a classical probability law, and an associated channel recovers the classical transition on that restriction. A separate sequence of incompatible measurements can give an order-dependent law [@barrett2007] [@lindblad1976].

### A physical interpretation needs evidence about the substrate and its measurements

A physical interpretation calls for evidence about the substrate and the measurements it supports, as research on magnetic sensitivity in avian cryptochrome illustrates [@xu2021cryptochrome]. Polycomputing likewise asks how a biological system can support distinct tasks across scales, each with its own measurable outcome [@bongard2023polycomputing].

### Which changes of observation or intervention distinguish a prediction from its rival?

In these settings, the comparison starts with a named biological prediction and asks which changes in observation, intervention, or scale can distinguish it from an alternative. The later sections ask whether the diagonal embedding recovers the authored classical channel exactly, and whether a separately specified sequential-measurement protocol gives order-dependent outcomes.
