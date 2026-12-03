# Research design

**Working title.** *Mechanism-informed graph policies for residual reinforcement-learning control of a low-cost hydroponic greenhouse: does the source of the structural prior matter?*

**Target journal.** *Smart Agricultural Technology* (Elsevier, open access).

This document is the study's single source of truth. It covers:
- the questions and hypotheses;
- the arms and the protocol;
- the gates and the compute plan;
- the code changes that must be completed before any training.

The literature behind every design choice is in **`docs/LITERATURE_REVIEW.md`**; citations below use the first author and year. The simulator is documented in `docs/SIMULATOR.md`.

**Status (2026-12-03).**
- The code checklist (§11) is implemented and its tests pass.
- All three graph sources are frozen (`frozen/graphs/`).
- **No training has run.** The next step is G0 close (§8: the `s0_checks` batch, then `freeze scale` and `freeze pid_simc`), then the gate-G1 pilot.

Exploratory runs made while the simulator and code were being built (`archive/`) are pilot evidence only. No number from them is reported as a result.

### Key design choices, and why

| Choice | Reason |
|---|---|
| The graph policy is a **heterogeneous, graph-masked GATv2** (HM-GATv2) | GATv2 has dynamic attention, so each actuator can rank its inputs differently (Brody 2022). Hard-masked attention is the best-supported way to put structure into a policy (Sferrazza 2024). Every graph arm has **identical parameters**, so the mask is the only thing that changes between them |
| **Three graph sources**: the mechanism-informed graph (handcrafted), the simulator causal graph and the data-derived causal graph | Which prior helps is an open question; no prior work compares graph sources (Literature review §4, §6) |
| The simulator causal graph is derived **over a horizon**, as direct effects with bootstrap stability | An instantaneous-rate graph drops slow mechanisms such as uptake → pH/EC, plant → reservoir and volume → EC (Weinberger 2020; Saltelli 2019) |
| A **masked MLP** arm with matched dependency structure | Separates "the right inputs" from "attention and message passing" (Germain 2015; Chen 2023) |
| The transfer claim is the **main test of structure**; the in-distribution test is non-inferiority | Structural priors help mainly under shift (Wang 2018; Wang 2022; Richens 2024) |
| A **stability gate G1** before any spending | Exploratory learners collapsed (crop death at about 22 days, from a credit-assignment horizon of about 2 days). Compute spent on an unstable learner is wasted |
| Seeds sized by a **power analysis** on Stage 2 variance (cap 10) | Colas 2018; Patterson 2024 |
| No recurrent learner and no encoder/critic-sharing ablations | Saves about 60 machine-hours. The arm set already covers the questions they would ask |

---

## 1. Problem, gap, contributions

**Problem.** Low-cost hydroponic greenhouses in Nepal and South Asia run simple threshold firmware on on/off relays (Bista 2026). Lettuce quality is the market criterion: tipburn, bolting and chlorosis. Quality depends on how climate and root-zone chemistry interact (Saure 1998; Frantz 2004), and fixed thresholds handle those interactions poorly.

**Gap.**
1. Greenhouse RL work targets energy in high-tech houses (Ajagekar 2023; Decardi-Nelson 2024; Mallick 2025). None of it addresses joint climate and nutrient control of an on/off, low-cost rig under a quality-first objective.
2. Residual RL over existing firmware has not been studied for greenhouses. The closest work is a soft action mask (Chen 2023).
3. Graph-structured policies have not been used in agricultural control at all.
4. In the wider RL literature, structural priors help transfer (Wang 2018; Wang 2022), but it is unresolved whether structure beats full attention (Kurin 2021 vs Sferrazza 2024). Nobody has compared where the graph comes from.

**Contributions.**
1. An open, documented, portable simulator of a low-cost hydroponic lettuce rig. It has provenance for every parameter, acceptance gates and sensitivity analysis. This contribution stands regardless of the RL outcome.
2. A fair comparison of residual RL against **tuned** classical control (rules and identified PID) under one currency-free, quality-first objective.
3. A controlled test of **graph-structured policies**. Three structural priors (the handcrafted mechanism-informed graph, the simulator causal graph, and a causal graph learned from rig logs) are compared against a complete graph and degree-preserving random graphs. Architecture and parameter count are held fixed.
4. A zero-shot transfer and robustness suite covering sites, rig scale, hardware loss, physics and faults, plus a robust-training study.

---

## 2. Questions, hypotheses and the primary analysis

Everything in this section is pre-registered (§7.7) and reported whatever the outcome.

**RQ1.** Does residual RL over tuned rule firmware beat tuned classical control without crop loss?

**RQ2.** Does a mechanism-informed graph prior make the residual policy transfer better, and are the *right* edges what matters, or only sparsity?

**RQ3.** Does the source of the prior matter: mechanism-informed (handcrafted), simulator causal, or data-derived causal?

**RQ4.** Does robust training improve transfer, and does RARL add anything beyond domain randomisation?

**Primary family** (5 tests, Holm-corrected, α = 0.05):

| | Hypothesis | Comparison | Metric | Success |
|---|---|---|---|---|
| **H1a** | Residual RL beats tuned rules | `mlp_residual` vs `rules_tuned` | w\*-score on test 2023, paired by scenario; IQM difference with stratified-bootstrap 95 % CI | Lower bound > 0, and crop-loss rate 0 |
| **H1b** | Residual RL beats tuned PID | `mlp_residual` vs `pid_tuned` | As H1a | As H1a |
| **H2** | The mechanism-informed graph transfers better than full attention | `gat_mechanism` vs `gat_complete` | **Transfer margin** (below), averaged over the Stage 4 families | Lower CI bound > 0 |
| **H3** | The right edges matter, not just sparsity | `gat_mechanism` vs `gat_rewired_mechanism` | Transfer margin | Lower CI bound > 0 |
| **H4** | The mechanism-informed graph is non-inferior in distribution | `gat_mechanism` vs `mlp_residual` | Test-2023 score, one-sided 95 % CI | Lower bound > −δ, with δ fixed at G2 (§7.5) |

**Transfer margin.** The score of the learner minus the score of `rules_tuned` *in the same perturbed condition*, with SCALE held at nominal. Averaging over conditions is the stratified bootstrap over families.

**Why the mechanism-informed graph is primary.** It is the proposal under test. Its provenance predates every other graph: it was handcrafted and committed on 2026-12-01 (`2f71fab`), before either causal graph existed. Putting only this graph in the primary family keeps the family small and the power high.

**Secondary, estimation only** (CIs reported, no claim of significance):
- **RQ3:**
  - `gat_causal_sim` and `gat_causal_data`, each against `gat_complete` and against its own random control (`gat_rewired_causal_sim`, `gat_rewired_causal_data`);
  - the ranking of the three sources;
  - their structural agreement (structural Hamming distance, precision, recall).
- **Structure vs attention:** `mmlp_*` (masked MLP) against `gat_*` of the same source; `mlp_residual_matched` against `gat_complete`.
- **RQ4:** {DR-wide, RARL+DR} × {`mlp_residual`, `gat_mechanism`} (Stage 5).
- **Per objective:** yield, quality, kWh per plant and resource units per plant, plus the hot year (2024) and results per season.
- **Training:** validation AUC, the score of the final vs the best checkpoint, the **collapse rate** (checkpoints with crop loss) and environment steps used.
- **Deployment:** shield blocks per day by actuator, relay switches per day, and actor parameters and floating-point operations per decision.
- **Interpretation:** integrated-gradients mechanism specificity, counterfactual sign tests and attention entropy.

---

## 3. System and simulator

The rig and simulator are as built and documented in `docs/SIMULATOR.md`.

**Rig.**
- 6 m² sunlit PE house in Dhulikhel: 1,550 m elevation, site pressure 84 kPa.
- 24 lettuce heads, a 60 L recirculating tank.
- **9 on/off actuators:** pH up, pH down, nutrients, inlet fan, exhaust fan, LED, heater, water top-up, evaporative cooler.
- **No shade screen** (decision).

**Model.**
- Three thermal nodes and one radiation budget.
- Penman–Monteith transpiration.
- Charge-balance pH with phosphate and carbonate buffers.
- Van Henten growth (1994).
- Quality: Ca-transport tipburn, thermal-time bolting, Fe chlorosis and necrosis.
- Exact closure of the energy, water and nutrient balances.

**Observation.** 38 entries; the residual wrapper adds the rules' proposal, making 47.

**Data.** ERA5 hourly weather, split chronologically:

| Role | Years |
|---|---|
| Train | 2019–2021 |
| Validation | 2022 |
| Test | 2023 |
| Hot test | 2024 |

Pokhara, Biratnagar and Jumla are **test-only** sites.

**Float-valve interlock (decision D1).** If the tank falls below 40 % of capacity, the water top-up is forced on.

- This is standard, cheap hardware on real rigs.
- It is part of the simulator, so it applies to every controller, even with the shield off.
- It removes a catastrophic path exploratory learners found: starving the tank, which concentrates EC and kills the crop about 22 days later. The shield only *blocks* commands and never forces one, so it could not prevent this.

---

## 4. Objective, reward and constraints

**Objectives.**
- Four objectives: yield, **quality** (the priority), kWh per plant, and resource units per plant.
- No currency.
- Crop loss is a hard constraint. It is enforced as a terminal penalty (`CROP_LOSS_PENALTY = 3`) and reported as a rate. Any method with a crop-loss rate above 0 on test fails H1.

**Normalisation and weights.**
- **SCALE** is the default rules' per-cycle result on training years (`frozen/scale.json`).
- **w\*** is chosen once from the **PID front**: CMA-ES tunes the PID at 15 preferences, and each tuning is scored on validation. The choice is architecture-neutral; the selection rule is in `select_w`.
- This is fixed-utility scalarisation, a legitimate single-policy setting (Hayes 2022).
- **Robustness to w:** C1 is re-checked at 2 alternative weight vectors fixed in advance (Tier C, §5.4).

**Shield.** The same shield wraps every controller. Each block costs λ = 3·10⁻⁵, a fixed global value. Blocks are logged per actuator.

**Shaping (training only).** The reward is shaped with a health potential: F = γΦ(s′) − Φ(s), with Φ = κ·health ≥ 0, κ = 3, and Φ(terminal) = 0.

This shaping is valid:
- The potential is non-negative, so dying is never rewarded (Grześ 2017).
- Harvest is a true terminal, and crop progress is in the observation (Pardo 2018).
- Shaping does not change which policy is optimal (Ng 1999).
- Evaluation always uses the **unshaped** reward.
- γ in F is the learner's own γ.

**Horizon.** At a 15-minute step, γ = 0.995 gives about 200 steps (50 h) and γ = 0.999 about 1,000 steps (10 days). A crop cycle is about 3,400 steps. The shaping and the float valve (D1) handle the delayed consequences of water and EC decisions that γ alone cannot reach (Jiang 2015).

---

## 5. Controllers, learners, and the graph policy

### 5.1 Classical

Every classical controller is told only the rig's tank capacity and lamp calibration.

| Controller | Description |
|---|---|
| `rules_default` | Lamp-compensated, outdoor-aware firmware |
| `rules_privileged` | The same rules on the true state (a reference) |
| `rules_tuned` | CMA-ES-tuned setpoints at w\*; it is also the residual base |
| `pid_simc` | Step-test identification on training years, then SIMC |
| `pid_tuned` | The PID-front point at w\* |

- The rules and the PID get the same CMA-ES budget (2 restarts × 20 generations); the restart is picked on validation.
- Bounds are agronomic limits, and any parameter that ends at a bound is reported.
- Optional reference: a privileged CEM-MPC (Stage 6). It is the model-based upper bound that reviewers in this field expect (Morcego 2023; Mallick 2025).

### 5.2 One PPO core for every learner

Following Engstrom 2020, Andrychowicz 2021 and Huang 2022:

| Setting | Value |
|---|---|
| Environments × steps per rollout | 8 × 512 |
| Epochs / minibatch | 10 / 256 |
| GAE λ / clip / entropy coefficient | 0.95 / 0.2 / 0.01 |
| Learning rate | Linear anneal |
| Target KL | 0.02 |
| Observation normalisation | Yes |
| Output-layer initialisation | 0.01 |
| **Critic** | **The same MLP 128×128 on the raw observation for every learner** |
| Training length | 2M steps, checkpoint every 250k |
| Model reported | **Best validation checkpoint**; the final checkpoint is reported too |

- Unavailable actuators are **masked in the logits** (forced to "off", excluded from the log-probability; Huang & Ontañón 2022), in addition to the availability input bit.
- The residual action per actuator is: 0 = follow the rules, 1 = force off, 2 = force on.
- The policy is initialised biased towards "follow", so training starts at the tuned firmware.

### 5.3 Graph policy: heterogeneous graph-masked GATv2 (HM-GATv2)

**Nodes (20, frozen in `graph_structure.py`):**
- 8 state nodes: air temperature, humidity, CO₂, light, pH, EC, water temperature, reservoir;
- the plant node (6 camera and quality features);
- 2 exogenous nodes: weather and time;
- 9 actuator nodes. Each carries its **previous action, availability bit and the rules' proposal**.

The nodes have different feature widths (1–6).

**Forward pass:**
1. **Heterogeneous encoders.** For each node, its own features are concatenated and projected into width d = 64 by *its own* input layer. A shared LayerNorm–ReLU–Linear layer follows. A learned **node-identity embedding** is added (MetaMorph, Gupta 2022), so even the complete-graph arm knows which node is which.
2. **L = 2 pre-LayerNorm blocks:**
   - h ← h + GATv2-MHA(LN(h); M)
   - h ← h + FFN(LN(h))

   with 4 heads. The score is the GATv2 score e_ij = aᵀ LeakyReLU(W_s h_i + W_t h_j + W_r r_ij), where r_ij is one of **3 learned direction embeddings**: self, cause→effect, effect→cause.
   - **Hard mask:** M = I + A + Aᵀ. The diagonal and the A-entries are tagged by direction, so actuators also hear about the variables they drive. Entries outside M are set to −∞.
   - No per-edge-type weights, so **parameters do not depend on the graph** (Literature review §3, on heterogeneous GNNs).
3. **Readout.** Each actuator's own final node vector, concatenated with an actuator-identity embedding, goes through **one shared head** (64 → 3 logits).
4. **Structural guarantee.** Actuator *a*'s logits depend only on nodes within L hops of *a* in M. Their gradient with respect to any other input is exactly zero. This is checked in a unit test.

**Arms of the same architecture.** Only M changes:

| Arm | M |
|---|---|
| `gat_mechanism` | The mechanism-informed graph (MIG, handcrafted) |
| `gat_causal_sim` | The simulator causal graph |
| `gat_causal_data` | The data-derived causal graph (PCMCI+) |
| `gat_complete` | All ones: full attention, AMORPHEUS-like (Kurin 2021) |
| `gat_rewired_{mechanism,causal_sim,causal_data}` | A degree-preserving rewiring of each source (Maslov & Sneppen 2002), **redrawn for each seed** |
| `gat_self` | M = I with a mean-pooled context added to the readout. A labelled exception: without pooling the actuators would be blind |

Parameter count is identical across all arms except `gat_self`, which has a slightly wider head.

**Masked MLP (`mmlp_*`).**
- The 47 inputs are concatenated, and the hidden units are split into 9 actuator groups.
- Group *a* is connected only to the inputs of nodes within L = 2 hops of *a* in M, and it outputs only *a*'s logits. This is a block-masked MLP in the spirit of MADE and StrNN.
- Its input→output dependency structure therefore equals the GNN's.
- Its width is set so its actor parameter count is within ±5 % of HM-GATv2's.

**Why L = 2.** Messages flow both ways, so reach grows quickly. In the mechanism-informed graph, each actuator reaches 7–12 of the 20 nodes at L = 2, but 13–15 at L = 3, which is close to complete. At L = 2 an actuator sees the variables it drives, plus those variables' other causes and effects: its mechanism neighbourhood. The masked MLP uses the same L.

**Measured.**
- HM-GATv2 actor: 91,211 parameters, identical for every source.
- `gat_self`: 95,307 parameters.
- Masked MLP: group width 82 for the mechanism-informed graph and 74 for the complete graph; the actor is within 1 % of HM-GATv2.
- Training speed on 4 CPU threads: 342 steps/s, about 1.6 h per 2M steps. The MLP residual runs at 606 steps/s, about 0.9 h.

**Unstructured.**
- `mlp_residual`: actor MLP 128×128, the C1 learner.
- `mlp_residual_matched`: actor MLP 266×266, matching HM-GATv2's actor parameter count (about 91k).
- `ppo_mlp`: pure RL, no rules.

### 5.4 Arm list and tiers

The number of seeds n_A comes from the power analysis in §7.4: default 10, capped at 10.

| Tier | Seeds | Arms |
|---|---|---|
| **A (primary)** | n_A | `mlp_residual`, `gat_mechanism`, `gat_complete`, `gat_rewired_mechanism` |
| **B (secondary)** | 5 | `gat_causal_sim`, `gat_causal_data`, `gat_rewired_causal_sim`, `gat_rewired_causal_data`, `mmlp_mechanism`, `mmlp_causal_sim`, `mmlp_causal_data`, `mmlp_complete`, `mlp_residual_matched`, `ppo_mlp` |
| **C (ablations / robustness)** | 3 | `gat_self`; `gat_mechanism_noprop` (the rules' proposal removed from the actuator nodes, a test for copying the proposal; de Haan 2019); `mlp_residual_w_alt1`, `mlp_residual_w_alt2` (C1 robustness to w) |
| **R (Stage 5)** | 5 | {`dr_wide`, `rarl_dr`} × {`mlp_residual`, `gat_mechanism`} |

---

## 6. The three graph sources

All three graphs are on the same 20 nodes and are frozen in `frozen/graphs/{mechanism,causal_sim,causal_data}.json` **before Stage 2**. None uses the validation, test or hot years, or the transfer test sites.

### 6.1 Mechanism-informed graph (`mechanism`)

- The handcrafted graph, drawn from domain knowledge (40 edges; committed in `2f71fab`), mapped mechanically onto the 20 study nodes, which gives **41 edges** (`frozen/graphs/mechanism.json`):
  - actuator names are renamed (`a_inlet` → `a_inlet_fan`, and so on);
  - the handcrafted graph had no weather node, so its `time → air_temp/humidity` (a proxy for weather) becomes `weather → air_temp/humidity` and `time → weather`.
- **The mapping was done mechanically, as delegated (D2).** No edge was taken from either causal graph. Any later amendment by the domain expert is listed in the file, with its date.

### 6.2 Simulator causal graph (`causal_sim`)

Derived from direct effects over a horizon rather than from instantaneous rates (Iwasaki & Simon 1986; Rubenstein 2018; Weinberger 2020).

1. **Direct effect over a horizon.** For a source *i* and a target *j*, run paired open-loop rollouts from operating point x₀ over horizon H:
   - the perturbed x_i (or the toggled actuator *i*) is injected **only into f_j**;
   - every other equation sees the nominal trajectory;
   - Δx_j(H) is therefore the *direct* effect. Without this, a long horizon gives an almost complete transitive closure.
2. **Horizons:** one control step, 1 h and 24 h. An edge exists if it is material at any H ≤ 24 h. Each edge is labelled with the shortest horizon at which it appears.
3. **Units.**
   - The perturbation is 10 % of the variable's operating range; an actuator is toggled fully.
   - The response is divided by a **materiality scale**, the control-relevant tolerance of j: T 0.5 K, RH 5 %, CO₂ 50 ppm, pH 0.1, EC 0.1 mS/cm, water T 0.5 K, volume 2 % of capacity, plant: 10 % of mid-cycle daily growth.
4. **Operating points** are sampled globally (Saltelli 2019), covering the season, crop stage and day or night:
   - training years at Dhulikhel, with domain-randomised physics draws;
   - trajectories from the default rules, rules with random setpoints, and a random-actuation policy (all under the shield).
5. **Thresholding.** An edge is material if μ\*/scale ≥ 1 at ≥ 10 % of points.
   - Both thresholds are swept: materiality from 0.5 to 2, and the fraction of points from 5 % to 25 %. The curves of edge count and of structural Hamming distance to the mechanism-informed graph are reported, and the chosen value must sit on a plateau.
   - Edges are kept if their **bootstrap frequency is ≥ 0.8** (B = 200, resampling whole days; Meinshausen & Bühlmann 2010).
6. **Result** (`frozen/graphs/causal_sim.json`).
   - 396 operating points; **34 edges**, 32 physical plus 2 knowledge edges. All have bootstrap frequency ≥ 0.92, and most 1.0.
   - The horizon method recovers slow mechanisms an instantaneous-rate graph misses: **plant → reservoir** and **plant → pH**, both material only at 24 h, and plant → water temperature.
   - Two slow mechanisms stay just below the pre-specified materiality: **plant → EC** (median 0.88 of the threshold at 24 h) and **reservoir → EC** (0.67).
   - The thresholds are **not** re-tuned after seeing these results. The sweep is reported: m = 0.5 gives 51 edges, m = 1 gives 35, m = 2 gives 22, all at q = 0.10.
   - Edges the mechanism-informed graph has but the simulator shows as immaterial over the rig's operating range:
     - pH → plant and EC → plant: growth is flat within the range the rig keeps pH and EC in; the effect is material at only 6 % and 1 % of points.
     - CO₂ → plant and the fans → CO₂: without CO₂ dosing, CO₂ varies little.

     These differences between the two graphs are a result for RQ3.

### 6.3 Data-derived causal graph (`causal_data`): what a real rig could learn from its own logs

1. **Logs.** Simulated rig logs of 2 crop cycles (about 70 days), from `rules_default` with **dither**: each actuator toggled at random on 5 % of steps, under the shield. Sensors are as noisy as the observation, aggregated to hourly. The dither avoids control confounding and gives actuator variance (Løvland 2022).
2. **Method.** PCMCI+ (Runge 2020; tigramite) with ParCorr, τ_max = 24 h and α = 0.01. Background knowledge:
   - no links into weather or time;
   - contemporaneous actuator–sensor links may exist only in the direction actuator → sensor (`-?>`: tested, not forced);
   - links into actuators (the control law) are allowed while searching and discarded from the graph;
   - node-level aggregation: an edge between nodes if any of their features is linked.
3. **Recovery study (cheap, CPU).** Precision, recall and structural Hamming distance of `causal_data` against `causal_sim`, as a function of log length (1, 2 and 4 cycles) and dither (0, 2 and 5 %). This tells a real rig how much logging it needs, and is a result in its own right.
4. **Result** (`frozen/graphs/causal_data.json`). **35 edges** (33 found plus 2 knowledge edges) from 49 feature links.
   - Recovered: each actuator's main target (the cooler → humidity effect is missed); the fan, lamp and heater effects on climate; weather → air temperature and humidity; air temperature → water temperature; reservoir → water temperature.
   - Missing: the slow plant mechanisms (plant → reservoir, plant → pH), which `causal_sim` has at 24 h.
   - Probably spurious: pH-down → CO₂, heater → light, inlet fan → light. These come from shared diurnal timing under the rules, even with dither. Kept as found: the graph is not edited after derivation.
   - Recovery of `causal_sim` (`results/graphs/recovery.json`; full comparison in `results/graphs/report.md`):
     - precision 0.47–0.63 and recall 0.35–0.59 across log lengths and dither levels;
     - dither raises recall (0.35 → 0.50 with 1 cycle), while longer logs do not help beyond 2 cycles: precision falls as spurious links accumulate.
     - So logging alone recovers about half of the mechanisms. This is a finding for RQ3, and a caution for rigs that would learn their graph from data.
   - Pairwise SHD: mechanism–causal_sim 21, causal_sim–causal_data 27, mechanism–causal_data 30. The three graphs have similar density (0.09–0.11), so differences in policy performance are not a density effect.
5. **Pitfalls stated in the paper:**
   - non-stationarity from the diurnal and seasonal cycles (Krich 2020);
   - near-determinism;
   - hourly averaging puts feedback in both directions into the same hour, which the orientation assumption (actuator → sensor) resolves by fiat;
   - ParCorr is linear.

### 6.4 Reported structural comparison

- The three adjacency matrices.
- Edges unique to each graph, each with a physical explanation.
- Structural Hamming distance, precision and recall for each pair.
- Each graph's density and its L-hop reach density. Reach density is a confound: the complete graph reaches everything in one layer.

---

## 7. Protocol

### 7.1 Scenarios

- **Validation:** 24 fortnightly starts in 2022.
- **Test:** weekly starts in 2023 (about 46).
- **Hot test:** weekly starts in 2024.
- Each scenario has its own seed, which fixes the physics draw and the noise, so all methods see identical conditions (paired design).
- The test set is opened once, for final models only (Cawley & Talbot 2010).

### 7.2 Transfer suite (Stage 4)

Zero-shot evaluation over 7 families (`experiments/stress.py`):
- `sites`: Pokhara, Biratnagar, Jumla;
- `scale`: geometric rig scaling;
- `hardware`: actuator unavailable;
- `physics`: beyond the domain-randomisation range;
- `sensors`: noise, drift, stuck sensors, camera dropout;
- `actuators`: derating, dosing error;
- `shield_off`.

Each condition is run on the test-2023 scenarios. The transfer margin is defined in §2.

### 7.3 Tuning (Stage 2, equal budget)

- **Grid:** γ ∈ {0.995, 0.999} × lr ∈ {1e-4, 3e-4} = 4 configurations, 2 tuning seeds (100, 101) × 1M steps each.
- **Selection** is by validation AUC.
- **Tuned for four representative learners:** `mlp_residual`, `gat_complete`, `mmlp_complete`, `ppo_mlp`.
  - Every `gat_*` arm inherits `gat_complete`'s configuration, and every `mmlp_*` arm inherits `mmlp_complete`'s.
  - This **favours the null hypothesis**: the control is tuned and the structured arms are not. A positive H2 or H3 is therefore conservative (Literature review §3).
- **Fixed a priori, not tuned:**
  - d = 64, L = 2, 4 heads;
  - λ;
  - κ;
  - the PPO core.

### 7.4 Seeds: a power analysis at G2

1. Take the seed-to-seed SD σ from the paired tuning seeds (pooled over configurations and learners, at the selected configuration). Add 20 % (Colas 2018).
2. Compute n for a one-sided paired test at α/5 (Holm's worst case), power 0.8, and effect δ_H, where δ_H is the smallest effect worth detecting, fixed now:
   - **0.05** normalised score for H1–H3;
   - the non-inferiority margin δ for H4.
3. n_A = min(10, max(5, n)). If n > 10, the pre-registration states the minimum detectable effect at n = 10 instead.
4. Classical controllers are deterministic given a scenario, so they need scenarios, not seeds.

### 7.5 Non-inferiority margin δ (H4)

δ is fixed in native units at G2, before any Stage 3 data. It is the **larger** of:
- 0.02 normalised score (about a 2 % change on the objective scale, judged agronomically negligible);
- 25 % of the Stage 1 gap between `pid_tuned` and `rules_default`, following the effect-preservation logic of FDA (2016).

### 7.6 Compute-saving rules that do not bias the results

**Allowed:**
- Stop and rerun a run that crashes or produces NaN, with the same seed.
- Successive halving *only inside Stage 2*.
- Gates G1–G3 stop a stage before it starts.

**Not allowed in Stages 3–5:**
- Killing, replacing or extending a seed because it performs badly.
- Collapsed seeds are data: they enter the score through their best checkpoint, and the collapse rate is reported.

### 7.7 Statistics and pre-registration

**Statistics** (`experiments/stats.py`):
- IQM over seed × scenario, with a stratified bootstrap over scenarios and seeds (Agarwal 2021).
- Probability of improvement.
- Performance profiles.
- Holm correction over the primary family.

**Pre-registration.** `PREREGISTRATION.md` follows the ADEMP structure (Morris 2019). It is committed and posted on OSF at G2, with:
- the frozen-commit hash;
- the frozen graphs, hyperparameters, n_A and δ;
- the transfer conditions;
- what each controller is told about a new rig;
- this section's analysis plan.

---

## 8. Gates, stages and compute

Hours are laptop- or Kaggle-equivalent machine-hours, estimated from pilot speeds: MLP residual about 1.2 h, graph policy about 2–2.5 h, PPO about 0.9 h per 2M steps. Gate G1 re-measures the graph-policy speed.

| Step | Content | Approx. h | Gate to pass before the next step |
|---|---|---|---|
| **Code** (done) | Implement §11 (HM-GATv2, masked MLP, graph derivations, D1, logit masking); unit tests | — | All tests pass, including the structural-guarantee test and parameter equality across graph arms (38 tests pass) |
| **G0 close** | G0 checks on the final simulator (calibration → `frozen/scale.json`, plausibility, actuator value, PID identification → `frozen/pid_simc.json`); Morris screening | ~3 | Bands hold, no artefacts. Tag `env-1.0` |
| **Graphs** (done) | Derive `causal_sim` (bootstrap) and `causal_data` (with the recovery study); mechanism-graph mapping | ~1 CPU | Slow edges recovered in `causal_sim` (§6.2, item 6); mapping logged (D2) |
| **Pilot → G1** | 1 seed × 2M each: `mlp_residual`, `gat_mechanism`, `gat_complete`, `ppo_mlp`, plus throughput timing | ~8 | **G1, stability:** for the residual learners, the best validation checkpoint beats `rules_default`, the crop-loss rate on validation is 0, and no learner loses crops for more than 1 checkpoint in a row after 500k. **If G1 fails, stop and fix: no Stage 1+ compute.** |
| **Stage 1** | SCALE, PID identification, PID front (15 tunings) → w\*, `rules_tuned`, baselines | ~80 CPU | w\* frozen |
| **Stage 2** | Tuning grid: 4 learners × 4 configurations × 2 seeds × 1M | ~30 | **G2:** hyperparameters, n_A and δ frozen; **pre-registration posted** |
| **Stage 3** | Tiers A, B and C (§5.4). At n_A = 10: A ≈ 87 h, B ≈ 87 h, C ≈ 23 h | ~200 | — |
| **Stage 4** | Transfer suite for all tier A and B models: 644 tasks (90 learner-seeds plus 2 classical controllers, × 7 families) | ~100 CPU | **G3:** Stage 4 finished (C4 uses the same metric) |
| **Stage 5** | Robust training (Tier R, 20 runs) + transfer suite | ~70 | — |
| Stage 6 (optional) | Privileged CEM-MPC on the test scenarios | ~25 CPU | — |

**Total ≈ 490 machine-hours** (+25 for Stage 6). About 60 % is CPU work that suits Kaggle CPU sessions.

The graph policy trains at about 1.6 h per 2M steps on CPU, so a GPU is optional.

**If compute must shrink**, in this order:
1. Drop the Tier C runs at alternative w; rescore the w\* trajectories instead.
2. Run the Stage 4 suite on 3 of the 5 Tier B seeds (saves about 25 CPU-h).
3. Reduce Tier B to 3 seeds.
4. Drop `mmlp_causal_data` and `gat_rewired_causal_data`.
5. Drop Stage 6.

The primary family (Tier A) is never cut.

---

## 9. Interpretation and deployment metrics

- **Mechanism specificity.** Integrated gradients (Sundararajan 2017), with the baseline at the mean validation observation. For each actuator: the attribution share on its own mechanism set (from `causal_sim`) minus the mean share on other actuators' sets, with chance levels and CIs.
- **Counterfactual sign tests.** For example, a −2 K step must not lower the heater's on-probability; +0.3 pH must not lower pH-down's on-probability. Reported as the fraction of states passing.
- **Attention** is reported as entropy per head and per layer, only as a diagnostic. It is not used as an explanation (Jain & Wallace 2019).
- **Deployment:**
  - relay switches per day, with relay life (rated cycles);
  - actor parameters and floating-point operations per decision; whether the policy fits an ESP32-class device;
  - shield blocks per day by actuator.

---

## 10. Threats to validity

| Threat | Mitigation |
|---|---|
| **Simulator validity (no rig data)** | Provenance table, plausibility bands, Morris screening; ranking robustness under the `physics` family; `docs/RIG_LOGGING.md`; optional shadow-mode rig run (D4). Claims are framed as *relative* rankings in simulation |
| Mechanism-informed graph contaminated by the causal graphs | The handcrafted graph was committed (`2f71fab`) before either existed; mechanical mapping; amendments logged (D2) |
| Graph sources differ in density | Each has its own degree-preserving random control; density and reach are reported; the threshold sweep is reported |
| Tuning favours one arm | Equal grid; graph arms inherit the complete-graph configuration (conservative) |
| Copying the rules' proposal | Tier C ablation `gat_mechanism_noprop`; residual override rate reported |
| Selection bias from best-checkpoint choice | Same rule for all learners; validation only; final checkpoint reported |
| Data-derived graph uses unrealistic logs | Noise and dither match what a rig can do; recovery reported as a function of log length |
| Multiple comparisons | 5-test Holm family; everything else is estimation |
| Quality model uncertainty | Morris on quality parameters; per-objective reporting |

---

## 11. Implementation checklist (before any training)

| # | Change | Files | Status |
|---|---|---|---|
| 1 | HM-GATv2 policy: per-node encoders, identity embeddings, masked GATv2 multi-head attention with 3 direction embeddings, pre-LN blocks, actuator readout, `self` variant, `proposal=False` ablation | `experiments/policies/gat.py` | done |
| 2 | Masked MLP: block-masked, L-hop reach, width-matched | `experiments/policies/masked_mlp.py` | done |
| 3 | Graph sources: `mechanism` mapping; `causal_sim` horizon-integrated direct effect with bootstrap; `causal_data` PCMCI+ with dither logs; recovery study; degree-preserving rewiring per seed; structural comparison report | `experiments/policies/graph_structure.py`, `experiments/graph_sources.py`, `frozen/graphs/` | done; all three frozen; recovery study in `results/graphs/` |
| 4 | Logit masking for unavailable actuators (all learners) | `experiments/policies/masking.py`, `agents.py` | done |
| 5 | Float-valve interlock (D1) | `hydroponics_env/config.py`, `env.py` | done, in the simulator, so it acts even with the shield off; logged as `info["float_valve"]` |
| 6 | Registry tiers A, B, C, R; Stage 2 inheritance; batches `s3_main` / `s3_secondary` / `s3_ablate` | `experiments/registry.py`, `batches.py`, `stress.py` | done |
| 7 | Tests: structural guarantee (HM-GATv2 and masked MLP), parameter equality, rewiring keeps degrees, exact direct-effect replay, logit masking, float valve, power analysis | `tests/` | done (38 pass) |
| 8 | Gate G1 (`python -m experiments gate g1`); power analysis and δ in `select-hyper` (writes `frozen/power.json`) | `experiments/tasks.py` | done |
| 9 | `tigramite==5.2.9.7` pinned | `requirements.txt` | done |

## 12. Open decisions

| | Decision | Recommendation |
|---|---|---|
| **D1** | Float-valve interlock (force the top-up on below 40 %) | **Adopted** (2026-12-02) |
| **D2** | Mechanism-graph sign-off (mapping onto the study nodes, any amendments) | Mechanical mapping done as delegated; amendments are possible until G2, and each is logged |
| **D3** | Primary graph for the hypotheses | `mechanism` (your proposal); `causal_sim` and `causal_data` secondary |
| **D4** | Shadow-mode rig run (the policy logs recommendations beside the firmware for 1–2 weeks) | Strongly recommended for *Smart Agricultural Technology* if the rig is available. No control risk |
| **D5** | Anonymity and repository | Out of scope (user decision) |

---

## 13. Paper plan (*Smart Agricultural Technology*)

1. Introduction: low-cost hydroponics in Nepal; the gap (§1).
2. Simulator and rig: provenance; G0 bands; sensitivity; comparison with existing RL environments (GreenLight-Gym, iGrow, CropGym, gym-DSSAT; Literature review §1).
3. Methods:
   - objective and w\*;
   - classical baselines;
   - residual RL;
   - the graph policy (HM-GATv2) and the three graph sources;
   - protocol.
4. Results:
   - (i) C1 table and per-objective radar;
   - (ii) the graph-source comparison: in-distribution forest plot and transfer forest plot;
   - (iii) structural comparison of the graphs and the PCMCI recovery curve;
   - (iv) robustness;
   - (v) interpretation and deployment.
5. Discussion: the Kurin vs Sferrazza question in process control; limits.
6. Data availability: the simulator, weather, frozen inputs and models on Zenodo.

**Deliverables:** highlights (3–5 bullets), graphical abstract, data statement.

---

## Running the work

The details of tasks, batches and outsourcing are in `outsourcing/README.md`.

- **Tasks** (`experiments/tasks.py`): verbs with `done.json`.
- **Batches:** `experiments/batches.py`.
- **Kaggle parts:** `outsourcing/`, pinned to tag `env-1.0`, with a version check when results are merged.
- **Freezing steps** write to `frozen/` and are committed.
