# Literature review (December 2026)

This review supports `RESEARCH_DESIGN.md`. Target journal: *Smart Agricultural Technology* (Elsevier).

**How it was done.** Four strands were searched in parallel and every reference checked against the publisher, arXiv, PMLR, the ACL Anthology or DOI records.

**What the labels mean.**
- **UNVERIFIED** means the record was found but a detail (the DOI, venue or finding) could not be confirmed. Such an item must be checked by hand before it is cited.
- Findings are taken from abstracts and indexed summaries unless stated otherwise. Each reference cited in the paper still needs a full-text read.

---

## 1. RL and optimal control of greenhouses and hydroponics

| Reference | Finding | Implication for this study |
|---|---|---|
| Hemming, de Zwart, Elings, Petropoulou, Righini (2020), *Sensors* 20(22):6430, doi:10.3390/s20226430 | Autonomous Greenhouse Challenge: all five AI teams beat the human-grower reference | Standard motivation; high-tech Dutch compartments, the opposite end from our rig |
| Cao et al. (2022), "iGrow", AAAI-22, arXiv:2107.05464 | Neural-network simulator plus optimiser; reports beating expert growers in a real tomato pilot | Precedent for simulator-trained control; reviewers will ask about our lack of a real trial |
| Zhang, Cao, Yao, An, Xiao, Luo (2021), "Robust model-based RL for autonomous greenhouse control", ACML, PMLR 157:1208–1223 | Model ensemble with worst-case-focused training | Supports the robustness stage (Stage 5) |
| Ajagekar, Mattson, You (2023), *Advances in Applied Energy* 9:100119, doi:10.1016/j.adapen.2022.100119 | Robust-optimisation DRL; about 57 % energy saving vs conventional control | Energy-centric greenhouse RL exists: our contribution must be quality, resources, the low-cost rig and structure |
| Decardi-Nelson & You (2024), *Nature Food*, doi:10.1038/s43016-024-01045-3 | DRL for lettuce plant factories over 10 climates; about 24 % energy saving | Closest high-profile lettuce RL work; multi-climate evaluation, like our site-transfer suite |
| Morcego, Yin, Boersma, van Henten, Puig, Sun (2023), *Computers and Electronics in Agriculture* 215:108372, doi:10.1016/j.compag.2023.108372 | DDPG vs MPC on the van Henten lettuce model (which one won: UNVERIFIED) | Template for a fair RL vs model-based comparison |
| Mallick, Airaldi, Dabiri, Sun, De Schutter (2025), *Smart Agricultural Technology* 10:100751, doi:10.1016/j.atech.2024.100751 | Q-learning tunes a parametrised MPC for lettuce; fewer constraint violations | **The main RL greenhouse paper in our target journal.** Cite it, and expect "why no MPC?" (see Stage 6) |
| van Laatum, van Henten, Boersma (2024), "GreenLight-Gym", arXiv:2410.05336 (venue UNVERIFIED) | RL benchmark environment; RL struggles with state constraints | Reviewers may ask why we did not use it: our rig is a different class (on/off, low-cost, hydroponic chemistry) |
| Xiao et al. (2025), "Grower-in-the-loop interactive RL", arXiv:2505.23355 (journal version UNVERIFIED) | PPO for a lettuce greenhouse with reward and policy shaping | Close PPO precedent |
| van Henten (1994), *Agricultural Systems* 45(1):55–72 | Validated lettuce dry-weight model | The basis of our growth module |
| van Straten, van Willigenburg, van Henten, van Ooteghem (2010), *Optimal Control of Greenhouse Cultivation*, CRC Press | The ladder from rule-based to feedback to optimal control | Frames our baselines: rules, tuned rules, PID, RL |
| Katzin, van Mourik, Kempkes, van Henten (2020), "GreenLight", *Biosystems Engineering* 194:61–81, doi:10.1016/j.biosystemseng.2020.03.010 | Open greenhouse model; energy error 1–12 % | The reference for energy modelling; our kWh numbers need a comparable plausibility statement |
| Boersma et al. (2022), robust sample-based MPC for lettuce, IFAC-PapersOnLine (DOI UNVERIFIED) | MPC under parametric uncertainty | MPC baseline precedent |

**Hydroponic chemistry and low-cost systems**

| Reference | Finding | Implication |
|---|---|---|
| Bugbee (2004), *Acta Horticulturae* 648:99–112 | Solution management; pH 5.5–6.5 | Agronomic bounds for the shield and tuning |
| Langenfeld & Bugbee (2024), *HortScience* | Uptake-driven pH drift; automated acid control | Supports our charge-balance pH with uptake-driven alkalinisation |
| Sulaiman, Yusof, Mohamed Nor (2025), *AgriEngineering* 7(2):43, doi:10.3390/agriengineering7020043 | Scoping review of 89 pH/EC dosing systems; adaptive dosing is an open need | Positions on/off RL dosing |
| Bista, Bista, Bhattarai, Ghimire (2026), *InJET-InDev* 2(2):238–249, doi:10.3126/injet-indev.v2i2.95731 | Nepali ESP32 rule-based pH/TDS dosing | Shows rule firmware is local practice, so the residual-over-rules framing is realistic |
| Cornell CEA extension material on Fe chelates (cite with care) | Fe-EDTA fails near pH 7 | Mechanistic basis for pH-dependent chlorosis |

**Learning and optimal control of the nutrient solution**

How many RL studies control a hydroponic root zone? Searches (December 2026) found **one**: Jung et al. (2019), a conference paper on tomato in rockwool. Every other RL study in §1 controls climate only. The rest of the nutrient-control literature is rule-based, fuzzy, neural-network or optimal control.

| Reference | Finding | Implication |
|---|---|---|
| Jung, Park, Kim, Jhin, Lee (2019), ASABE Annual International Meeting, paper 1900951, doi:10.13031/aim.201900951 (abstract read; full text paywalled) | Closed soilless tomato on rockwool: a feedback neural network predicts substrate water content and EC, and "the reinforcement learning was designed to find the best combination of the EC levels" and nutrient-injection volumes. Compared with a commercial controller in a greenhouse (trial details not in the abstract). RL algorithm not stated in the abstract | **The only RL study on nutrient-solution control found.** It sets EC setpoints and dose volumes for substrate tomato; ours is joint climate and root-zone control of an on/off hydroponic rig, with pH chemistry and a quality objective. Cite it, so that the gap claim is not "first RL for nutrients" |
| Karimzadeh, McAllister, Ahmed (2026), "OptiDose", *Computers and Electronics in Agriculture* 243:111428, ScienceDirect pii S0168169926000232 (DOI not yet confirmed) | Finite-horizon optimal control of six fertiliser sources to keep N, P, K, Ca, Mg and S in range for hydroponic lettuce; 30-day horizon, daily resolution. Reports higher water- and fertiliser-use efficiency than a single-shot recipe. Not RL | Model-based state of the art for hydroponic dosing. It controls individual ions daily; we control bulk EC and pH at 15 min alongside climate. Supports the "why no MPC?" answer and Stage 6 |
| Catota-Ocapana, Minaya-Andino, Astudillo, Pichoasamin (2025), "Smart control models used for nutrient management in hydroponic crops: a systematic review", *IEEE Access* 13:13070–13087, doi:10.1109/ACCESS.2025.3526171 (number of RL studies UNVERIFIED) | PRISMA review of smart nutrient-control models: CNN, DNN, LSTM, fuzzy logic and RL among them | The review to cite for the state of hydroponic nutrient control. Read the full text and quote its RL count before citing |
| Massey (2026), "Comparative analysis of classical and reinforcement learning controllers for hydroponic germination optimization in a stochastic digital twin environment", MSc thesis, Columbus State University (abstract only; full text embargoed until March 2028) | PID vs PPO, SAC and DQN (Stable-Baselines3) for temperature, humidity and light in a simulated germination stage; SAC has the highest reward and PID the lowest variance. No pH or EC | Hydroponic RL in name, but climate only and germination only. Cite as grey literature at most |

**RL simulation environments for crop and greenhouse control**

These are the open environments a reviewer may ask us to benchmark on. None models a hydroponic nutrient solution, and none has on/off actuators. That is why our simulator is a contribution and why benchmarking on them would not test H1–H4 (RESEARCH_DESIGN.md §2).

| Environment | Crop and system | Actions | Root zone (pH, EC) | Underlying model | Code |
|---|---|---|---|---|---|
| **GreenLight-Gym**: van Laatum, van Henten, Boersma (2025), *IFAC-PapersOnLine* 59(23):437–442 (AgriControl 2025), arXiv:2410.05336 | Tomato, high-tech glasshouse with supplementary lighting | 6 continuous: boiler, CO₂ injection, thermal screen, roof vents, lamps, blackout screen | No | GreenLight (Katzin 2020) in C++/CasADi; simplified Vanthoor tomato yield model. Reward: fruit revenue minus heating, CO₂ and lamp costs, minus climate-bound penalties | Open (AGPL-3.0) |
| **iGrow**: Cao et al. (2022), AAAI, arXiv:2107.05464 | Tomato, high-tech greenhouse (pilot in Liaoyang, China) | 4 control variables: temperature, CO₂, illumination, irrigation (action type UNVERIFIED) | No | Learned neural-network simulator (climate, growth, yield), calibrated on data | In supplementary material; public repository UNVERIFIED |
| **CropGym**: Overweg, Berghuijs, Athanasiadis (2021), arXiv:2104.04326 | Winter wheat, open field | 1 discrete: weekly nitrogen dose (0–120 kg/ha) | No (soil N only) | LINTUL-3 in PCSE | Open |
| **gym-DSSAT**: Gautron, Padrón, Preux, Bigot, Maillard, Emukpere (2022), arXiv:2207.03270 (Inria RR-9460) | Maize, open field | Fertilisation, irrigation, or both | No (soil N and water) | DSSAT | Open (Inria GitLab) |
| **This study** | Lettuce, low-cost sunlit hydroponic house (Dhulikhel, 1,550 m) | 9 on/off relays: pH up and down, nutrient dosing, inlet and exhaust fans, LED, heater, water top-up, evaporative cooler | **Yes**: charge-balance pH, EC, uptake, reservoir volume and temperature | Three-node thermal model, Penman–Monteith transpiration, van Henten growth, Ca-transport tipburn, bolting, Fe chlorosis | Open (Zenodo at submission) |

No open RL environment for plant factories, vertical farms or hydroponics was found. Jans-Singh et al. (2020, *Data-Centric Engineering* 1) built a digital twin of a hydroponic farm, which is not an RL environment.

**Answer to "why not GreenLight-Gym?"** It is a high-tech tomato glasshouse with continuous actuators and no root zone. Our hypotheses concern root-zone chemistry, on/off control and a quality objective, and the graph priors are defined on our rig's variables. Porting to GreenLight-Gym would be a separate study. Generality is tested instead by the Stage 4 transfer suite (sites, scale, hardware, physics, faults).

**Lettuce quality physiology**

| Reference | Finding | Implication |
|---|---|---|
| Saure (1998), *Scientia Horticulturae* 76:131–147, doi:10.1016/S0304-4238(98)00153-8 | Tipburn is a local Ca deficit | Ca-transport tipburn model |
| Frantz, Ritchie, Cometti, Robinson, Bugbee (2004), *J. Amer. Soc. Hort. Sci.* 129(3):331–338 | Faster growth raises Ca demand; air blown on the growing point removes tipburn | Links the fans to quality, a controllable mechanism |
| Collier & Tibbitts (1982), *Horticultural Reviews* 4:49–65 (full text not seen) | Night root pressure supplies Ca | Night-humidity term |
| Han, Truco, Lavelle, Michelmore (2021), *Frontiers in Plant Science* 12:632708, doi:10.3389/fpls.2021.632708 | Heat and long days accelerate bolting | Thermal-time bolting; interacts with lamp photoperiod |

## 2. Residual RL and RL over existing controllers

| Reference | Finding | Implication |
|---|---|---|
| Silver, Allen, Tenenbaum, Kaelbling (2018), "Residual Policy Learning", arXiv:1812.06298 | A residual improves imperfect, non-differentiable base controllers | Foundation of our residual design |
| Johannink et al. (2019), ICRA, doi:10.1109/ICRA.2019.8794127 | Concurrent residual RL for robot control | As above |
| Chen, Xu, Wei (2023), *Agriculture* 13(1):141 | Soft action mask from expert rules for on/off greenhouse actuators | **Closest greenhouse analogue.** Contrast their mask with our follow/off/on residual |
| Liu et al. (2023), "RUBICON", ACM e-Energy | Rule policy used as a regulariser in building control | An alternative way to combine rules and RL |
| Bie, Xu, Wang (2026), arXiv:2607.11959 (residual detail UNVERIFIED) | Reportedly a bounded residual over a GreenLight-Gym rule controller | Cite defensively once verified |

No verified prior work gives a follow/force-off/force-on parameterisation for on/off actuators. We describe it as the discrete analogue of additive residuals.

## 3. Graph- and structure-informed policies

| Reference | Finding | Implication |
|---|---|---|
| Wang, Liao, Ba, Fidler (2018), "NerveNet", ICLR | GNN policy over the body graph: about equal to an MLP in distribution, with gains in transfer | **Expect structure to pay off under shift, not in distribution.** Hence C2 is non-inferiority and C3 is transfer |
| Huang, Mordatch, Pathak (2020), "Shared Modular Policies", ICML, PMLR 119:4455–4464 | One shared module per actuator, local communication | Precedent for the shared actuator readout head |
| Kurin, Igl, Rocktäschel, Böhmer, Whiteson (2021), "My body is a cage", ICLR, arXiv:2010.01856 | Removing morphology did not hurt GNN policies; an unmasked transformer (AMORPHEUS) beat them | **The main counter-hypothesis.** Our complete-mask arm is AMORPHEUS-like and must be strong and equally tuned |
| Hong, Yoon, Kim (2022), "SWAT", ICLR | Structural embeddings restore the value of morphology | Soft structural bias; not an arm here (compute) |
| Gupta, Fan, Ganguli, Fei-Fei (2022), "MetaMorph", ICLR, arXiv:2203.11931 | Unmasked transformer with node identity generalises | Every arm gets learned node-identity embeddings |
| Sferrazza, Huang, Liu, Lee, Abbeel (2024), "Body Transformer", CoRL, PMLR 270:3407–3424, arXiv:2408.06316 | Attention masked by M = I + A beats an unmasked transformer and an MLP | **The closest template.** Hard mask including self-loops |
| Luo, Yao, Xiao (2025), "GCNT", IJCAI, arXiv:2505.15211 | GCN plus transformer with a distance bias | Recent evidence that structure helps |
| Suzuki et al. (2026), arXiv:2603.00182 (numbers UNVERIFIED) | Compares hard, mixed and soft masks; hard masks optimise more stably | Supports a hard mask as primary |
| Veličković et al. (2018), "GAT", ICLR, arXiv:1710.10903 | Masked attention over neighbours | |
| Brody, Alon, Yahav (2022), "How attentive are GATs?", ICLR, arXiv:2105.14491 | GAT attention is static (one ranking for every query); GATv2 is dynamic at the same cost | **Use GATv2.** Each actuator must be able to rank sensors differently |
| Dwivedi & Bresson (2021), arXiv:2012.09699; Ying et al. (2021), "Graphormer", NeurIPS | Graph transformers with a hard mask vs a soft distance bias | Hard-masked GATv2 is formally a graph-masked transformer |
| Schlichtkrull et al. (2018), R-GCN, ESWC; Wang et al. (2019), HAN, WWW; Hu et al. (2020), HGT, WWW | Heterogeneous GNNs: type-specific maps to a common width | **Per-edge-type weights would make the parameter count depend on the graph.** We use per-node encoders and a fixed set of 3 direction embeddings, so all graph arms have identical parameters |
| Alon & Yahav (2021), ICLR; Topping et al. (2022), ICLR | Over-squashing at hub nodes | Report it; a fully adjacent last layer would undo the mask, so it is not used |
| Rusch, Bronstein, Mishra (2023), arXiv:2303.10993 | Over-smoothing survey | Pre-LN residual blocks, small L; log the similarity between actuator embeddings |
| Parisotto et al. (2020), ICML, arXiv:1910.06764; Zhai et al. (2023), ICML, arXiv:2303.06296 | Transformer instability in RL; attention-entropy collapse | Gating or pre-LN; log the attention entropy per head |
| Germain et al. (2015), "MADE", ICML, arXiv:1502.03509; Chen et al. (2023), "StrNN", NeurIPS, arXiv:2311.02221 | Binary weight masks enforce the input→output dependency structure | **Basis of the masked-MLP arm.** Its mask must equal the L-hop reach of the GNN, so dependency structure is matched |
| Huang & Ontañón (2022), "Invalid action masking", FLAIRS-35, arXiv:2006.14171 | Masking logits gives a valid policy gradient | Mask an unavailable actuator's logits, not only its input bit |
| Maslov & Sneppen (2002), *Science* 296:910, doi:10.1126/science.1065103 | Degree-preserving rewiring | The random-graph control, redrawn for every seed |

**Causal-structure-informed RL**

| Reference | Finding | Implication |
|---|---|---|
| Boutilier, Dearden, Goldszmidt (2000), *AI* 121:49–107, doi:10.1016/S0004-3702(00)00033-3 | Factored MDPs | Formal frame |
| Wang, Xiao, Xu, Zhu, Stone (2022), "CDL", ICML, PMLR 162:23151–23180 | Sparse causal dynamics generalise better out of distribution | Supports the transfer hypothesis (C3) |
| Huang et al. (2022), "ASR", ICML, PMLR 162:9260–9279; Huang et al. (2022), "AdaRL", ICLR | A structural graph of the factored state supports control and adaptation | |
| Seitzer, Schölkopf, Martius (2021), NeurIPS, arXiv:2106.03443 | State-dependent action influence | An alternative edge definition (not used) |
| Ding et al. (2022), "GRADER", NeurIPS, arXiv:2207.09081 | A causal-graph prior aids generalisation | |
| Mutti et al. (2024), ICLR, arXiv:2310.07518 | Even a partial expert graph prior helps efficiency | Supports the mechanism-informed graph |
| Richens & Everitt (2024), ICLR, arXiv:2402.10877 | Robustness to shift requires an approximate causal model | Motivates C3 and C4 |
| de Haan, Jayaraman, Levine (2019), "Causal confusion", NeurIPS | A policy can latch onto a nuisance correlate | **The rules' proposal on each actuator node invites copying.** Ablate it (Tier C) |
| Berkes et al. (2025), "HVAC-GRACE", NeurIPS CCAI workshop | Heterogeneous building graph for HVAC transfer | Graph RL in buildings uses spatial graphs, not mechanism graphs |

**Interpretability.** Sundararajan, Taly, Yan (2017), Integrated Gradients, ICML. Jain & Wallace (2019); Wiegreffe & Pinter (2019).

Attention weights are not explanations. The defensible claims are:
- the **structural guarantee**: under a hard mask with L layers, an actuator's logits have zero gradient with respect to nodes outside its L-hop neighbourhood;
- integrated-gradients **specificity** within that neighbourhood.

## 4. Causal graphs from dynamical systems

| Reference | Finding | Implication |
|---|---|---|
| Iwasaki & Simon (1986), *AI* 29:3–32 (DOI UNVERIFIED); (1994), *AI* 67:143–194 | Causal ordering: x_i causes x_j if it appears in ẋ_j | Our simulator graph *is* the dynamic causal ordering; the threshold adds a magnitude judgement on top |
| Mooij, Janzing, Schölkopf (2013), UAI, arXiv:1304.7920; Rubenstein et al. (2018), UAI, arXiv:1608.08028 | ODEs → (dynamic) structural causal models | A horizon-integrated graph is a legitimate causal object |
| Bongers, Forré, Peters, Mooij (2021), *Ann. Statist.* 49(5):2885–2915, doi:10.1214/21-AOS2064 | Cyclic SCMs | Justifies keeping cycles (crop feedback) |
| Weinberger (2020), *Phil. Sci.* 87(5):841–856, doi:10.1086/710760 | Causal representations are relative to timescale | **The horizon is a reported parameter of the graph** |
| Himpe (2018), "emgr", *Algorithms* 11(7):91; Lall, Marsden, Glavaški (2002) (venue UNVERIFIED) | Empirical Gramians integrate the response over a finite horizon | Precedent for horizon-integrated sensitivity; no prior builds graphs this way, so that part is ours |
| Morris (1991), *Technometrics* 33:161–174; Sobol' & Kucherenko (2009), *Math. Comput. Simul.* 79:3009–3017 | Elementary effects; derivative-based global sensitivity measures (DGSM) | Report each edge as an elementary-effect statistic (μ*, σ) |
| Saltelli et al. (2019), *Environ. Model. Softw.* 114:29–39, doi:10.1016/j.envsoft.2019.01.012 | One-at-a-time local sensitivity analysis is usually invalid | Sample operating points globally (sites, seasons, random actuation) |
| Meinshausen & Bühlmann (2010), *JRSS-B* 72:417–473; Friedman, Goldszmidt, Wyner (1999), UAI | Stability selection; bootstrap edge confidence | Keep edges with bootstrap frequency ≥ 0.8 |
| Runge et al. (2019), *Science Advances* 5:eaau4996, doi:10.1126/sciadv.aau4996; Runge (2020), PCMCI+, UAI, PMLR 124:1388–1397 | Causal discovery from autocorrelated time series | **The data-derived graph** (tigramite) |
| Runge et al. (2019), *Nature Communications* 10:2553; Krich et al. (2020), *Biogeosciences* 17:1033–1061 | Pitfalls: non-stationarity (diurnal cycles) creates false links | Weather and time are exogenous; no links into them |
| Løvland, Grimstad, Imsland (2022), arXiv:2211.05613 | Control confounding in closed-loop data | Logs need **dither** (random safe toggles); controller links x→u are discarded |
| Granger (1969); Schreiber (2000); Sugihara et al. (2012), *Science* 338:496 | Granger causality, transfer entropy, convergent cross mapping | Related work only |

**Gap.** No verified study compares handcrafted and data-derived causal graphs as inductive biases for RL. One preprint reports that missing edges hurt more than extra ones (arXiv:2209.04744, UNVERIFIED). Our graph-source comparison fills this gap.

## 5. Empirical methodology

| Reference | Use in the protocol |
|---|---|
| Henderson et al. (2018), AAAI, doi:10.1609/aaai.v32i1.11694 | Fix seeds, code version and hyperparameters; report every run |
| Colas, Sigaud, Oudeyer (2018), arXiv:1806.08295 | Size the number of seeds from pilot variance; Welch tests; small-n tests are anti-conservative, so add 20 % |
| Agarwal et al. (2021), NeurIPS, arXiv:2108.13264 | IQM, stratified bootstrap, probability of improvement, performance profiles |
| Patterson, Neumann, White, White (2024), *JMLR* 25(318) | Overall protocol; baselines; experimenter bias |
| Jordan et al. (2020), ICML, PMLR 119 | Report tuning cost |
| Eimer, Lindauer, Raileanu (2023), ICML, PMLR 202:9104–9149 | Equal tuning budget; tuning seeds separate from test seeds |
| Cawley & Talbot (2010), *JMLR* 11:2079–2107 | Selection bias: evaluate final scores only on scenarios never used for selection |
| Holm (1979), *Scand. J. Stat.* 6:65–70 | Family-wise correction |
| FDA (2016), non-inferiority guidance | Fix and justify the margin in advance |
| Morris, White, Crowther (2019), *Stat. Med.* 38:2074–2102 | ADEMP skeleton for the pre-registration |
| Bertinetto et al. (eds.) (2021), PMLR vol. 148; Hofman et al. (2023), arXiv:2311.18807; OSF template | Pre-registration format |
| Engstrom et al. (2020), ICLR; Andrychowicz et al. (2021), ICLR; Huang et al. (2022), "37 PPO details", ICLR blog | One PPO core for every learner; observation normalisation; small output-layer initialisation; summed MultiDiscrete log-probabilities |
| Ng, Harada, Russell (1999), ICML; Grześ (2017), AAMAS 565–573 | Potential-based shaping; **Φ = 0 at terminal states and Φ ≥ 0**, otherwise death is rewarded |
| Pardo et al. (2018), ICML, PMLR 80:4045–4054 | Harvest is a true terminal, so crop progress goes in the observation (it already does) |
| Jiang et al. (2015), AAMAS | Effective-horizon trade-off when choosing γ |
| Dohare et al. (2024), *Nature* 632:768–774; Nikishin et al. (2022), ICML; Juliani & Ash (2024), NeurIPS | Late-training collapse and loss of plasticity. **Report the collapse rate per method**; best-validation checkpoint |
| Tobin et al. (2017), IROS; Pinto et al. (2017), "RARL", ICML; Kirk et al. (2023), *JAIR* 76:201–264 | Domain randomisation, adversarial robustness, a zero-shot evaluation protocol |
| Alshiekh et al. (2018), AAAI, doi:10.1609/aaai.v32i1.11797 | Shielding (post-posed shield); report intervention rates with and without the shield |
| Hayes et al. (2022), *AAMAS Journal* 36:26, doi:10.1007/s10458-022-09552-y | A known, fixed linear utility makes a single-policy method legitimate. Frame ours as scalarisation, with robustness to w |

## 6. Novelty assessment

To our knowledge (searches as of December 2026):

1. **No graph-structured, GNN or causal-graph-structured RL *policy* has been published for greenhouse, hydroponic or agricultural control.** Graphs appear only in microclimate *prediction* (arXiv:2502.17371) and in HVAC or ventilation control with spatial graphs.
2. **No study compares the *source* of the structural prior** (mechanism-informed vs simulator causal vs data-derived causal) with the architecture and parameters held fixed, nor uses degree-preserving random controls or a dependency-matched masked MLP.
3. **Residual RL over tuned on/off firmware for joint climate and nutrient control of a low-cost hydroponic rig** appears unpublished. The closest are a soft action mask over rules (Chen et al. 2023) and RL-tuned MPC (Mallick et al. 2025). RL on the nutrient solution has been tried once that we found (Jung et al. 2019, EC setpoints and dose volumes for substrate tomato), so the claim is *joint* climate and root-zone control, not "first RL for nutrients".
5. **No open RL environment models a hydroponic nutrient solution.** The existing ones (GreenLight-Gym, iGrow, CropGym, gym-DSSAT) cover glasshouse climate or open-field soil.
4. **A quality-first, currency-free objective** (Ca-transport tipburn, bolting, chlorosis) has not been used in greenhouse RL that we found.

**Wording.** Say "first in hydroponic and greenhouse control", never "first residual or graph RL".

## 7. What reviewers in this field are likely to raise, and our answers

| Risk | Answer in the design |
|---|---|
| Simulation only, no rig validation | Provenance table, plausibility bands (G0), Morris sensitivity, ranking robustness across perturbed simulator parameters, `docs/RIG_LOGGING.md`; optional shadow-mode rig run (open decision D4) |
| Quality models are heuristic | Each functional form cited; sensitivity analysis; claims stated as relative rankings, not absolute quality predictions |
| No model-based baseline | Privileged CEM-MPC reference (Stage 6) as an upper bound; tuned PID and tuned rules as deployable baselines; rationale: on/off actuators and an ESP32-class rig |
| Weights chosen to favour RL | w\* chosen on the *classical* PID front (architecture-neutral), on validation only; results per objective; C1 robustness at 2 alternative weight vectors |
| Why not benchmark on GreenLight-Gym? | Different class of system: no root zone, continuous actuators, tomato glasshouse; our hypotheses and graphs need the root zone and on/off relays. Environment comparison table in §1; generality via the Stage 4 transfer suite |
| Structure vs capacity | Identical parameters across all graph arms (only the mask changes); parameter-matched MLP; degree-preserving random graphs; masked MLP with matched dependency structure |
| Deployability | Relay switches per day, inference parameter count and floating-point operations per decision, sensor-fault and outage stress tests |
| Anonymity | The repository is public under the author's name. Check whether SAT's review is single- or double-blind (UNVERIFIED) before posting links |

## 8. *Smart Agricultural Technology*: practicalities

These come from search snippets; the guide for authors returned HTTP 403 to automated fetching, so confirm on the live site.

- **Scope:** "practical applications and smart systems that integrate advanced computing with electronic instrumentation or controls for agricultural planning and production". Fully open access, ISSN 2772-3755.
- **APC:** about USD 1,800 per DOAJ. Elsevier's low- and middle-income waiver may apply to Nepal-based authors; confirm.
- **Required:** highlights (Elsevier convention: 3–5 bullets of ≤ 85 characters) and a data-availability statement. Software and models count as research data, so deposit the simulator, weather data and trained models on Zenodo with a DOI.
- **Optional:** graphical abstract (encouraged). Follow Elsevier's generative-AI disclosure policy.
- **Word limit and article type:** UNVERIFIED; check the guide.
