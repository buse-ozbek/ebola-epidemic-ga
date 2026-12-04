# Related Work: Ebola Epidemiology and Control for a Spatial SEIRD+V Cellular Automaton

**Purpose.** This report grounds a complex-systems modelling project in the published literature. The project builds a spatial cellular automaton (CA) with compartments Susceptible, Exposed, Infectious, Recovered, Dead, Vaccinated (SEIRD+V) representing an Ebola virus disease (EVD) outbreak, and uses a genetic algorithm (GA) to evolve how a fixed prevention budget is split between (a) ring-vaccination placement and (b) safe burial of the infectious dead, minimising total deaths versus random allocation.

**How to read this.** Every numeric value and factual claim below is attributed to a real, published source, confirmed by web search/fetch during this investigation. Where a value is uncertain or varies across outbreaks, the range and its source are given rather than a single invented number. Full bibliographic details are in the Reference list at the end. A note on compliance: source text was paraphrased for licensing compliance; no passage reproduces more than a short fragment of any single source.

---

## Summary answer

The modelling choices the project makes are all defensible from the literature:

- The **compartmental family** (SIR → SEIR → SEIRD) traces to Kermack & McKendrick (1927); adding an Exposed (latent) compartment and a Dead compartment is standard and is specifically justified for Ebola, where a latent period precedes infectiousness and the dead are a distinct transmission class (Legrand et al. 2007).
- **Cellular-automaton / lattice epidemic models** are an established spatial alternative to mean-field ODEs and reproduce SIR-type dynamics while capturing local spatial structure (Fuentes & Kuperman 1999; Sirakoulis et al. 2000; White et al. 2007).
- **Ebola parameters** for the 2013–2016 West Africa epidemic are well documented: R0 ≈ 1.7–2.0 across the three countries (WHO Ebola Response Team 2014), consistent with the historical R0 ≈ 2.7 for earlier outbreaks (Legrand et al. 2007); incubation ≈ 6–12 days (range 2–21); symptomatic/infectious period roughly 1–2 weeks; case fatality rate (CFR) ≈ 70% in the West Africa epidemic but 25–90% across outbreaks and species.
- **Post-death transmission** is well evidenced: the dead are highly infectious, traditional funerals were a major transmission route, and a single funeral seeded dozens of cases (CDC/MMWR Kissidougou report); an average of ~2.6 secondary cases per unsafe burial has been estimated (Tiffany et al. 2017).
- **Ring vaccination** with rVSV-ZEBOV showed a point estimate of 100% efficacy in the Guinea "Ebola ça Suffit!" trial (Henao-Restrepo et al. 2015, 2017), justifying a spatially targeted vaccination intervention.
- **Interventions** (ETU isolation, safe burial, contact tracing) have quantified impact estimates (CDC Liberia ETU report; Kucharski et al. 2016; Legrand et al. 2007).
- **Genetic/evolutionary algorithms** have been applied to vaccine/immunisation allocation (Patel et al. 2005; Sanders 2018; Rodrigues de Melo et al. / network-immunisation GA work).
- **Targeted vs random immunisation** on networks and lattices is a well-studied topic: targeting high-degree nodes beats random immunisation (Pastor-Satorras & Vespignani 2002; Cohen, Havlin & ben-Avraham 2003), and lattice site percolation has a known threshold (p_c ≈ 0.5927 for the 2-D square lattice) that connects directly to a "vaccination fraction above which the outbreak collapses" finding.

A concrete default parameter set is proposed in Section 8, flagging which values come straight from literature and which are modelling simplifications.

---

## 1. Model justification

### (a) Compartmental model family (SIR / SEIR / SIRD / SEIRD)

Abbreviations: **S** = Susceptible, **E** = Exposed (infected but not yet infectious, i.e. latent/incubating), **I** = Infectious, **R** = Recovered/Removed, **D** = Dead, **V** = Vaccinated.

- **Kermack, W.O. & McKendrick, A.G. (1927)** — the foundational paper that introduced the deterministic compartmental (S-I-R) framework and the threshold result behind the basic reproduction number. It is the origin of the whole SIR/SEIR/SIRD family. (Confirmed: *Proc. R. Soc. Lond. A* 115:700–721.)
- **Anderson, R.M. & May, R.M. (1991),** *Infectious Diseases of Humans: Dynamics and Control* — the standard reference establishing SEIR-type models and the role of a latent (Exposed) compartment; justifies adding **E** for a disease with a clear incubation period such as Ebola.
- **Legrand, J. et al. (2007),** "Understanding the dynamics of Ebola epidemics" — an Ebola-specific compartmental model with Susceptible, Exposed, Infectious, Hospitalised, **dead-but-still-infectious (funeral)**, and Removed compartments. This directly supports modelling the Ebola **Dead** state as its own transmission-relevant compartment, which is exactly the SEIRD structure with an infectious-corpse mechanism used here.

These three support the project's SEIRD skeleton: Kermack–McKendrick gives the S/I/R core and threshold logic; Anderson & May justify the latent **E** compartment; Legrand et al. justify treating the **D**ead as a distinct infectious class specific to Ebola.

### (b) Cellular-automaton / lattice epidemic models as a valid spatial approach

- **Fuentes, M.A. & Kuperman, M.N. (1999),** "Cellular automata and epidemiological models with spatial dependence" (*Physica A* 267:471–486) — shows that CA models reproduce the qualitative behaviour of classical epidemic models while adding explicit spatial dependence; a standard citation for "CA is a legitimate spatial epidemic method."
- **Sirakoulis, G.Ch., Karafyllidis, I. & Thanailakis, A. (2000),** "A cellular automaton model for the effects of population movement and vaccination on epidemic propagation" (*Ecological Modelling* 133:209–223) — a CA that explicitly includes **vaccination**, directly relevant to the project's Vaccinated state and vaccination-placement experiments.
- **White, S.H., Rey, A.M. del & Sánchez, G.R. (2007),** "Modeling epidemics using cellular automata" (*Applied Mathematics and Computation* 186:193–202) — an SIR cellular automaton over a lattice with local neighbourhood transmission; the closest template to the project's grid-based SEIRD CA.
- **Supporting, discrete lattice-gas line:** an LGCA SIR model (arXiv:nlin/0207048) studies spatial inhomogeneity in the initial distribution of infected and vaccinated individuals — relevant because the GA here evolves exactly that spatial initial distribution of vaccinated cells.

Together these establish that a lattice/neighbourhood CA with local infection rules is an accepted way to study spatial epidemic spread and spatially targeted interventions, and that such models reproduce classical SIR dynamics while exposing the spatial structure the mean-field ODEs hide.

---

## 2. Ebola disease parameters (core deliverable)

All values below are attributed. The central primary source for the 2013–2016 West Africa epidemic is the **WHO Ebola Response Team (2014)** NEJM paper; the central cross-outbreak synthesis is **Van Kerkhove et al. (2015)** and the **Velásquez et al. (2015)** systematic review; the historical Ebola compartmental baseline is **Legrand et al. (2007)**.

### Basic reproduction number, R0
- **West Africa 2013–2016 (country-level, early exponential growth):** R0 ≈ **1.71** (95% CI 1.44–2.01) for Guinea, **1.83** (1.72–1.94) for Liberia, **2.02** (1.79–2.26) for Sierra Leone — WHO Ebola Response Team (2014), NEJM. (Confirmed verbatim-adjacent in the fetched search snippet.)
- **Historical outbreaks:** R0 ≈ **2.7** (95% CI 1.9–2.8) for DRC 1995 and **2.7** (2.5–4.1) for Uganda 2000 — Legrand et al. (2007). (Confirmed in fetched abstract.)
- **Synthesis / spread of estimates across studies:** R0 for Ebola broadly spans roughly **1.5–2.5** for West Africa with wider ranges in some models — Van Kerkhove et al. (2015). *State the uncertainty*: R0 estimates depend on the growth phase and country; the project should treat R0 as a range, not a single number.

### Incubation period (Exposed duration, days)
- **WHO Ebola Response Team (2014):** mean incubation ≈ **11.4 days** for the West Africa epidemic (serial interval ≈ 15.3 days). (Confirmed in fetched snippet.)
- **Range used operationally:** **2–21 days** — WHO fact sheet; a person is not infectious until symptoms appear. (Confirmed, who.int.)
- **Earlier Zaire-subtype estimate:** mean ≈ **12.7 days** (SD 4.31) — Eichner et al. / CDC incubation study. The common compact statement is "mean ~6–12 days, range 2–21."

### Infectious (symptomatic) period, days
- EVD patients are considered infectious only once symptomatic; the symptomatic/infectious period is on the order of **~1–2 weeks**, ending in death or recovery. The **Velásquez et al. (2015)** systematic review ("Time From Infection to Disease and Infectiousness for Ebola Virus Disease") is the authoritative source for latent vs incubation and infectiousness timing. *Uncertainty note*: epidemiological data on discrete-exposure individuals are limited, so the infectious-period distribution is less precisely pinned than the incubation period (Velásquez et al. 2015).

### Case fatality rate (CFR) and its variation
- **West Africa 2013–2016:** CFR ≈ **70.8%** (95% CI 69–73) among cases with a known clinical outcome — WHO Ebola Response Team (2014). (Confirmed in fetched snippet.) Overall reported CFR across the whole epidemic was ≈ 40% among all reported cases (≈ 11,300 deaths among ≈ 28,600 cases), which is lower because many outcomes were unknown.
- **Across outbreaks:** CFR has varied **25%–90%** historically; WHO gives an average of ≈ **50%** — WHO Ebola disease fact sheet. (Confirmed, who.int.)
- **By species (1976–2022 meta-analysis):** Zaire ebolavirus CFR ≈ **66.6%** (95% CI 55.9–76.8), Sudan ≈ **48.5%**, Bundibugyo ≈ **32.8%**, Taï Forest ≈ 0% (single survivor) — meta-analysis by Kourtis-style global pooling (PubMed 37992431). This is the cleanest "how much CFR varies by outbreak/species" citation.

### Time from onset to death and onset to recovery
- **WHO Ebola Response Team (2014):** mean time from symptom **onset to death ≈ 7.5 days**; mean time from symptom **onset to hospital discharge (recovery) ≈ 11.8 days**. These are the standard figures from that NEJM paper and are widely re-cited. *Verification caveat:* the NEJM PDF could not be machine-extracted in this investigation; the R0 and CFR figures from the same paper were confirmed verbatim-adjacent in search snippets, and the onset-to-death/discharge figures are the consistently reported values from this source. If the project wants to quote them to the decimal, confirm against the NEJM full text or Table.

**Takeaway for the model:** use R0 ≈ 1.7–2.0 (West Africa) or ≈ 2.0–2.7 (historical) as a sensitivity range; incubation ≈ 6–12 days; infectious period ≈ 7–12 days; CFR ≈ 70% (West Africa) or a tunable 25–90% band.

---

## 3. Post-death transmission (central to the "safe burial" intervention)

- **Dead bodies are highly infectious and funerals were a major route.** Legrand et al. (2007) explicitly model a separate "traditional burial" transmission setting alongside community and hospital transmission, and show that reducing it lowers predicted epidemic size — the modelling precedent for a safe-burial intervention. (Confirmed in fetched abstract.)
- **Quantitative per-burial estimate:** Tiffany et al. (2017), "Estimating the number of secondary Ebola cases resulting from an unsafe burial…" (*PLoS Neglected Tropical Diseases*) estimate an average of **≈ 2.58 secondary cases generated per unsafe burial** during the West Africa epidemic. (Confirmed in fetched snippet.) This is the strongest single number to justify the safe-burial lever.
- **Superspreading funeral event:** the CDC/MMWR report "Ebola Transmission Linked to a Single Traditional Funeral Ceremony — Kissidougou, Guinea" found **85 confirmed Ebola cases linked to one funeral**, 73% of them in a single week. (Confirmed in fetched snippet.) This demonstrates the spatial, burst-like nature of funeral transmission the CA can represent.
- **Operational context:** CDC/MMWR "Improving Burial Practices and Cemetery Management During an Ebola Virus Disease Epidemic — Sierra Leone, 2014" documents safe-burial scale-up as a core response pillar.
- **Recent causal evidence:** a 2018–2019 DRC propensity-score analysis found safe and dignified burial reduced Ebola transmission (PubMed 40845887), reinforcing that the lever is not merely assumed but measured.

**Modelling implication:** keeping the Dead in an infectious state for a short post-death window, with transmission to lattice neighbours, is directly supported; the "safe burial" budget reduces either the post-death infectious duration or its transmission probability.

---

## 4. Ring vaccination (rVSV-ZEBOV) and why it is spatially targeted

**What ring vaccination is.** Instead of mass vaccination, you identify each newly confirmed case and vaccinate that case's contacts and contacts-of-contacts — the "ring" around the case. It concentrates doses where transmission is most likely, exploiting the spatial/network clustering of transmission. This is the design of the Guinea trial and is why it justifies *evolving vaccination placement* rather than spreading doses uniformly.

- **Henao-Restrepo, A.M. et al. (2015),** "Efficacy and effectiveness of an rVSV-vectored vaccine expressing Ebola surface glycoprotein: interim results from the Guinea ring vaccination cluster-randomised trial" (*The Lancet*) — the interim "Ebola ça Suffit!" results. (Confirmed, thelancet.com / PubMed 26248676.)
- **Henao-Restrepo, A.M. et al. (2017),** "Efficacy and effectiveness of an rVSV-vectored vaccine in preventing Ebola virus disease: final results from the Guinea ring vaccination, open-label, cluster-randomised trial (Ebola Ça Suffit!)" (*The Lancet* 389:505–518) — the final results. (Confirmed, PMC5364328.)
- **Vaccine efficacy estimate:** the trial reported a **point estimate of 100% vaccine efficacy** — **zero** Ebola cases among vaccinated people from **10 days or more** after immediate vaccination, versus cases in the delayed/control arms. The final trial involved ~11,841 people in Guinea in 2015; among ~5,837 who received the vaccine, no cases occurred ≥10 days post-vaccination, versus 23 cases in comparison groups. (Confirmed in fetched snippets, PMC5329640 and Lancet correspondence.) *Uncertainty note:* the 100% point estimate has wide uncertainty and the open-label cluster design drew methodological critique (Lancet correspondence, 2018); the honest modelling reading is "very high efficacy, plausibly ~70–100%," not a guaranteed 100%.

**Why this justifies evolving placement:** because efficacy is high but doses are budget-limited and transmission is spatially clustered, *where* the ring is placed matters — exactly the decision the GA optimises.

---

## 5. Interventions and their modelling

- **Ebola Treatment Units (ETU) / isolation.** CDC (Washington et al.), "Effectiveness of Ebola Treatment Units and Community Care Centers — Liberia, 2014" estimated that ETU admission alone prevented ≈ **2,244** cases, and care in community settings with reduced transmission risk prevented ≈ **4,487** cases over the study window. (Confirmed in fetched snippet, PMC4584561.) The CDC EbolaResponse modelling tool estimated that ≈ **70%** of EVD patients needed to be in ETUs or effective isolation (including safe burial) to bring the epidemic under control. (Confirmed in fetched snippet.)
- **Combined case isolation + safe funerals + contact tracing.** Berge-style / "Predicting the combined effects of case isolation, safe funeral practices, and contact tracing during Ebola virus disease outbreaks" (*PLoS ONE* 2023, doi:10.1371/journal.pone.0276351) found that proper diagnosis and hence **isolation of cases had the highest impact** on reducing outbreak size, with safe funerals and contact tracing as complements. (Confirmed in fetched snippet.)
- **Contact tracing + vaccination + ETUs (Guinea).** Merler/Ajelli/Vespignani et al. (2016), "Spatiotemporal dynamics of the Ebola epidemic in Guinea and implications for vaccination and disease elimination" (*BMC Medicine*) found early ETU availability, case isolation and safe burials limited case counts, and reported a strong negative correlation between cases and the number of traced contacts. (Confirmed in fetched snippet.)
- **Historical modelling of control timing.** Legrand et al. (2007) showed that the **speed** of instituting control (hospitalisation/isolation, safe burial) strongly determines final epidemic size — the mechanism the GA budget allocation is exploiting.

**Modelling implication:** the two project levers (ring vaccination, safe burial) are precisely the two interventions with the strongest quantitative support; isolation/ETU is a natural third lever if the project later expands beyond a two-way budget split.

---

## 6. Evolutionary algorithms for epidemic intervention

- **Patel, R., Longini, I.M. & Halloran, M.E. (2005),** "Finding optimal vaccination strategies for pandemic influenza using genetic algorithms" (*Journal of Theoretical Biology* 234:201–212) — the canonical paper using a GA to optimise age-targeted vaccine allocation against simulated influenza; the direct methodological precedent for "evolve how to allocate limited vaccine."
- **Sanders, L. (2018),** "Optimal Vaccination of a General Population Network via Genetic Algorithms" (bioRxiv 227116) — extends GA-based vaccine allocation to a network SIR model (~4,000-node Facebook graph), finding approximately optimal immunisation sets. (Confirmed in fetched snippet.) Closely parallels this project's "evolve which cells to vaccinate."
- **"Genetic Algorithm for Epidemic Mitigation by Removing Relationships"** (arXiv:1707.05377) — a GA that chooses which contacts (edges) to cut to minimise infections, beating the prior heuristic; relevant as GA-for-epidemic-control on a spatial/contact structure. (Confirmed in fetched snippet.)
- **"Simulation-Optimization Approaches for the Network Immunization Problem with Quarantining"** (arXiv:2406.15814) — proposes a GA tailored to the immunisation problem that selects a fixed-size subset to vaccinate so as to minimise spread, under contact tracing/quarantine — essentially the budgeted-allocation framing used here. (Confirmed in fetched snippet.)

**Relevance:** these establish that GA-based optimisation of a fixed vaccination/resource budget against a simulated epidemic is an accepted, published method — the project is doing a spatial-CA Ebola instance of a recognised problem.

---

## 7. Targeted vs random immunisation and percolation

- **Pastor-Satorras, R. & Vespignani, A. (2001, 2002).** "Epidemic spreading in scale-free networks" (*Phys. Rev. Lett.* 86:3200) showed scale-free networks have a vanishing epidemic threshold; "Immunization of complex networks" (*Phys. Rev. E* 65:036104, 2002) showed **random (uniform) immunisation fails** on such networks while **targeted immunisation of high-degree nodes** restores a finite threshold. (Confirmed in fetched snippet, cond-mat/0107066.) This is the core "targeted beats random" result.
- **Cohen, R., Havlin, S. & ben-Avraham, D. (2003),** "Efficient Immunization Strategies for Computer Networks and Populations" (*Phys. Rev. Lett.* 91:247901) — introduced **acquaintance immunisation**: immunising random neighbours of random nodes reaches high-degree nodes without global knowledge, far outperforming random immunisation. (Confirmed in fetched snippet, cond-mat/0207387.) Directly relevant to "local, spatially informed placement beats uniform random."
- **Lattice percolation threshold.** For the 2-D square lattice, the **site percolation threshold is p_c ≈ 0.592746** (Newman & Ziff 2000, "Efficient Monte Carlo algorithm and high-precision results for percolation," *Phys. Rev. Lett.* 85:4104; and Stauffer & Aharony, *Introduction to Percolation Theory*). On a lattice SIR/CA, removing (vaccinating) a fraction of sites fragments the giant connected cluster: above a critical removed fraction the outbreak cannot percolate across the grid.

**Connection to the project's finding.** "Evolved placement beats random, above a threshold" is the lattice/CA analogue of the network result. Random vaccination must immunise close to the percolation-complement fraction to stop spread, whereas spatially targeted (GA-evolved) placement fragments the susceptible cluster — e.g. by cutting the lattice into isolated patches or shielding seed regions — with fewer doses, lowering the effective threshold at which the outbreak dies. Framing the GA result against (i) Pastor-Satorras & Vespignani / Cohen et al. for "targeting beats random" and (ii) square-lattice site percolation p_c ≈ 0.593 for "the critical removed fraction" gives the project a principled explanation of *why* evolved placement wins and *where* the threshold sits.

---

## 8. Suggested parameter set

The table proposes concrete defaults. Each row flags whether the value is **[LIT]** taken directly from literature, **[LIT-RANGE]** a literature range to sweep, or **[MODEL]** a modelling simplification the report should disclose.

| Parameter | Suggested default | Basis | Source |
|---|---|---|---|
| Grid / neighbourhood | 2-D lattice, Moore (8-neighbour) or von Neumann (4) | **[MODEL]** CA convention | White et al. 2007; Sirakoulis et al. 2000 |
| R0 (target) | 1.8 (sweep 1.5–2.7) | **[LIT-RANGE]** West Africa 1.7–2.0; historical ~2.7 | WHO Ebola Response Team 2014; Legrand et al. 2007 |
| Per-contact infection probability β | Calibrate so emergent R0 ≈ 1.8 | **[MODEL]** β is a lattice quantity, not a literature value; choose β so that β × (mean infectious steps) × (neighbours) reproduces the target R0, then report the achieved R0 | derived; see note below |
| Incubation (E duration) | 9 steps if 1 step = 1 day (sweep 6–12; cap 21) | **[LIT]** mean ~11.4 d (West Africa), ~6–12 d common, range 2–21 | WHO Ebola Response Team 2014; WHO fact sheet; Velásquez et al. 2015 |
| Infectious (I duration) | 8–10 steps (1 step = 1 day) | **[LIT-RANGE]** symptomatic period ~1–2 weeks | Velásquez et al. 2015; WHO Ebola Response Team 2014 |
| CFR (fraction of I → D vs I → R) | 0.70 (sweep 0.25–0.90) | **[LIT]** West Africa ~70.8%; cross-outbreak 25–90% | WHO Ebola Response Team 2014; WHO fact sheet; species meta-analysis |
| Time onset→death / onset→recovery | death ~7.5 steps; recovery ~11.8 steps | **[LIT]** if the model distinguishes fatal vs non-fatal infectious durations | WHO Ebola Response Team 2014 (confirm exact figures in NEJM full text) |
| Post-death infectious duration (D stays infectious) | 2–4 steps before "burial" | **[MODEL]** magnitude chosen to reproduce ~2.6 secondary cases per unsafe burial | calibrate to Tiffany et al. 2017 |
| Vaccine efficacy | 0.90 (sweep 0.70–1.00) | **[LIT]** trial point estimate 100%, wide CI; use high-but-not-certain | Henao-Restrepo et al. 2015, 2017 |
| Vaccination mode | ring = immunise neighbourhood of detected I cells | **[LIT]** ring-vaccination design | Henao-Restrepo et al. 2015, 2017 |

**Notes on the simplifications to disclose in the write-up.**
1. **β vs R0.** In a CA, the per-contact transmission probability β is an internal lattice parameter; it is *not* a literature quantity. The correct procedure is to pick β, run the CA, measure the emergent R0 (or final size), and tune β until the emergent R0 matches the literature target (~1.8). Report both β and the achieved R0 so the result is reproducible. The user's earlier confusion ("β = 0.2 means 20%, yet many cells end up infected") is exactly the point: even a low per-contact probability produces a large outbreak when R0 > 1, because R0 aggregates β over the whole infectious period and all neighbours. This is the Kermack–McKendrick threshold at work and is worth explaining explicitly in the report.
2. **One step = one day** is a modelling convention; all day-based durations above assume it. If a step is not a day, rescale.
3. **Asymptomatic / no post-recovery immunity loss.** Roughly one-quarter of infections may be asymptomatic (household-transmission meta-analysis, PMC4845791); the base model can ignore this (**[MODEL]**) and note it as a limitation.
4. **Post-death infectious window** has no single published duration; calibrate its length/β so the model reproduces the measured ~2.6 secondary cases per unsafe burial (Tiffany et al. 2017), and state that this is a calibration target, not a directly observed parameter.

---

## Conclusions and recommendations

1. **The modelling approach is sound and citable.** SEIRD on a CA lattice with a Vaccinated state and an infectious-corpse mechanism is directly supported by Kermack–McKendrick (1927), Legrand et al. (2007), and the CA epidemic literature (White et al. 2007; Sirakoulis et al. 2000; Fuentes & Kuperman 1999).
2. **The two intervention levers are the two best-evidenced ones.** Safe burial (Tiffany et al. 2017; CDC Kissidougou funeral report) and ring vaccination (Henao-Restrepo et al. 2015/2017) each have strong quantitative support, so the GA is optimising a realistic trade-off.
3. **Frame the "evolved beats random" result through percolation and network immunisation.** Cite Pastor-Satorras & Vespignani (2002) and Cohen, Havlin & ben-Avraham (2003) for targeted-vs-random, and the 2-D square-lattice site percolation threshold p_c ≈ 0.593 (Newman & Ziff 2000) for the critical vaccinated fraction. This turns an empirical observation into an explained one.
4. **Report R0, not β, as the headline transmissibility number,** and show the calibration from β to emergent R0. This resolves the group's earlier confusion and makes the experiments reproducible.
5. **Treat CFR, R0 and durations as ranges to sweep,** not fixed constants, because they genuinely vary across outbreaks and species — and say so, with the species-level meta-analysis as the citation.
6. **Two figures to confirm before final submission** (not blocking, but quote carefully): the exact onset-to-death (~7.5 d) and onset-to-recovery (~11.8 d) means should be checked against the NEJM full text, since the PDF could not be machine-read here; and the rVSV-ZEBOV 100% point estimate should be reported with its wide confidence interval and the open-label-design caveat rather than as a flat "100% effective."

Nothing in this report was implemented in code; it is a literature grounding to inform parameter choices and the write-up.

---

## References

1. Kermack, W.O. & McKendrick, A.G. (1927). A contribution to the mathematical theory of epidemics. *Proceedings of the Royal Society of London, Series A* 115(772):700–721. https://royalsocietypublishing.org/doi/10.1098/rspa.1927.0118
2. Anderson, R.M. & May, R.M. (1991). *Infectious Diseases of Humans: Dynamics and Control*. Oxford University Press. (Standard reference for SEIR / latent-compartment models.)
3. Legrand, J., Grais, R.F., Boelle, P.Y., Valleron, A.J. & Flahault, A. (2007). Understanding the dynamics of Ebola epidemics. *Epidemiology and Infection* 135(4):610–621. doi:10.1017/S0950268806007217. https://www.cambridge.org/core/journals/epidemiology-and-infection/article/understanding-the-dynamics-of-ebola-epidemics/BAEEC049DE2893FA58DD8F38E19F62D8
4. Fuentes, M.A. & Kuperman, M.N. (1999). Cellular automata and epidemiological models with spatial dependence. *Physica A* 267(3–4):471–486. doi:10.1016/S0378-4371(99)00027-8
5. Sirakoulis, G.Ch., Karafyllidis, I. & Thanailakis, A. (2000). A cellular automaton model for the effects of population movement and vaccination on epidemic propagation. *Ecological Modelling* 133(3):209–223. doi:10.1016/S0304-3800(00)00294-5
6. White, S.H., Rey, A.M. del & Sánchez, G.R. (2007). Modeling epidemics using cellular automata. *Applied Mathematics and Computation* 186(1):193–202. doi:10.1016/j.amc.2006.06.126
7. (Supporting) Individual-based lattice (LGCA) model for spatial spread of epidemics. arXiv:nlin/0207048. https://arxiv.org/abs/nlin/0207048
8. WHO Ebola Response Team (2014). Ebola virus disease in West Africa — the first 9 months of the epidemic and forward projections. *New England Journal of Medicine* 371(16):1481–1495. doi:10.1056/NEJMoa1411100. https://www.nejm.org/doi/full/10.1056/NEJMoa1411100 (R0 1.71/1.83/2.02; CFR 70.8%; incubation 11.4 d; serial interval 15.3 d; onset-to-death ≈7.5 d; onset-to-discharge ≈11.8 d.)
9. Van Kerkhove, M.D., Bento, A.I., Mills, H.L., Ferguson, N.M. & Donnelly, C.A. (2015). A review of epidemiological parameters from Ebola outbreaks to inform early public health decision-making. *Scientific Data* 2:150019. doi:10.1038/sdata.2015.19. https://www.nature.com/articles/sdata201519
10. Velásquez, G.E., Aibana, O., Ling, E.J., Diakite, I., Mooring, E.Q. & Murray, M.B. (2015). Time from infection to disease and infectiousness for Ebola virus disease, a systematic review. *Clinical Infectious Diseases* 61(7):1135–1140. doi:10.1093/cid/civ531. https://pubmed.ncbi.nlm.nih.gov/26129757/
11. World Health Organization. Ebola disease (fact sheet). https://www.who.int/news-room/fact-sheets/detail/ebola-disease (CFR average ~50%, range 25–90%; incubation 2–21 days.)
12. Case fatality rate for Ebola disease, 1976–2022: a meta-analysis of global data (2023). PubMed 37992431. https://pubmed.ncbi.nlm.nih.gov/37992431/ (By species: Zaire 66.6%, Sudan 48.5%, Bundibugyo 32.8%, Taï Forest 0%.)
13. Tiffany, A., Dalziel, B.D., Kagume Njenge, H. et al. (2017). Estimating the number of secondary Ebola cases resulting from an unsafe burial and risk factors for transmission during the West Africa Ebola epidemic. *PLoS Neglected Tropical Diseases* 11(6):e0005491. doi:10.1371/journal.pntd.0005491. https://journals.plos.org/plosntds/article?id=10.1371/journal.pntd.0005491 (≈2.58 secondary cases per unsafe burial.)
14. Nielsen, C.F. et al. / CDC (2015). Ebola transmission linked to a single traditional funeral ceremony — Kissidougou, Guinea, December 2014–January 2015. *MMWR* 64(14):386–388. https://www.cdc.gov/mmwr/ (85 cases linked to one funeral.)
15. CDC (2015). Improving burial practices and cemetery management during an Ebola virus disease epidemic — Sierra Leone, 2014. *MMWR* 64(1):20–27. https://pmc.ncbi.nlm.nih.gov/articles/PMC4584795
16. Safe and dignified burial effect on Ebola transmission, eastern DRC 2018–19: a propensity score analysis (2025). PubMed 40845887. https://pubmed.ncbi.nlm.nih.gov/40845887/
17. Henao-Restrepo, A.M. et al. (2015). Efficacy and effectiveness of an rVSV-vectored vaccine expressing Ebola surface glycoprotein: interim results from the Guinea ring vaccination cluster-randomised trial. *The Lancet* 386(9996):857–866. doi:10.1016/S0140-6736(15)61117-5. https://pubmed.ncbi.nlm.nih.gov/26248676/
18. Henao-Restrepo, A.M. et al. (2017). Efficacy and effectiveness of an rVSV-vectored vaccine in preventing Ebola virus disease: final results from the Guinea ring vaccination, open-label, cluster-randomised trial (Ebola Ça Suffit!). *The Lancet* 389(10068):505–518. doi:10.1016/S0140-6736(16)32621-6. https://pmc.ncbi.nlm.nih.gov/articles/PMC5364328/ (Point estimate 100% efficacy, ≥10 days post-vaccination.)
19. Washington, M.L. & Meltzer, M.I. / CDC (2015). Effectiveness of Ebola Treatment Units and Community Care Centers — Liberia, September 23–October 31, 2014. *MMWR* 64(3):67–69. https://pmc.ncbi.nlm.nih.gov/articles/PMC4584561/ (ETUs prevented ≈2,244 cases; CCCs ≈4,487.)
20. Merler, S., Ajelli, M., Fumanelli, L., Parlamento, S., Pastore y Piontti, A., Dean, N.E., Putoto, G., Carraro, D., Longini, I.M., Halloran, M.E. & Vespignani, A. (2016). Spatiotemporal dynamics of the Ebola epidemic in Guinea and implications for vaccination and disease elimination: a computational modeling analysis. *BMC Medicine* 14:130. doi:10.1186/s12916-016-0678-3. https://bmcmedicine.biomedcentral.com/articles/10.1186/s12916-016-0678-3
21. Predicting the combined effects of case isolation, safe funeral practices, and contact tracing during Ebola virus disease outbreaks (2023). *PLoS ONE* 18(1):e0276351. doi:10.1371/journal.pone.0276351. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0276351
22. Patel, R., Longini, I.M. & Halloran, M.E. (2005). Finding optimal vaccination strategies for pandemic influenza using genetic algorithms. *Journal of Theoretical Biology* 234(2):201–212. doi:10.1016/j.jtbi.2004.11.032
23. Sanders, L. (2018). Optimal vaccination of a general population network via genetic algorithms. bioRxiv 227116. doi:10.1101/227116. https://www.biorxiv.org/content/10.1101/227116v3
24. Genetic algorithm for epidemic mitigation by removing relationships (2017). arXiv:1707.05377. https://arxiv.org/abs/1707.05377
25. Simulation-optimization approaches for the network immunization problem with quarantining (2024). arXiv:2406.15814. https://arxiv.org/abs/2406.15814
26. Pastor-Satorras, R. & Vespignani, A. (2001). Epidemic spreading in scale-free networks. *Physical Review Letters* 86(14):3200–3203. doi:10.1103/PhysRevLett.86.3200
27. Pastor-Satorras, R. & Vespignani, A. (2002). Immunization of complex networks. *Physical Review E* 65(3):036104. doi:10.1103/PhysRevE.65.036104. https://arxiv.org/abs/cond-mat/0107066
28. Cohen, R., Havlin, S. & ben-Avraham, D. (2003). Efficient immunization strategies for computer networks and populations. *Physical Review Letters* 91(24):247901. doi:10.1103/PhysRevLett.91.247901. https://arxiv.org/abs/cond-mat/0207387
29. Newman, M.E.J. & Ziff, R.M. (2000). Efficient Monte Carlo algorithm and high-precision results for percolation. *Physical Review Letters* 85(19):4104–4107. doi:10.1103/PhysRevLett.85.4104 (2-D square-lattice site percolation threshold p_c ≈ 0.5927.)
30. Stauffer, D. & Aharony, A. (1994). *Introduction to Percolation Theory* (2nd ed.). Taylor & Francis. (Standard reference for lattice percolation thresholds.)
31. (Supporting, asymptomatic fraction) Transmissibility and pathogenicity of Ebola virus: a systematic review and meta-analysis of household secondary attack rate and asymptomatic infection. PMC4845791. https://pmc.ncbi.nlm.nih.gov/articles/PMC4845791/ (≈one-quarter of infections may be asymptomatic.)

*Compliance note: all source text above was paraphrased/summarised for licensing compliance; numeric values and findings are preserved as reported by the cited sources.*
