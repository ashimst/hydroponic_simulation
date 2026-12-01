# Research design: robust, auditable residual RL for a hydroponic greenhouse

Living document. It states what the study claims, how each claim is tested, where each
stage stands, and where the protocol has deviated from its own rules (and how that is
handled). Update the status columns as stages finish.

*Last updated: 2026-12-01.*

---

## 1. Thesis

On a real, on/off-actuated greenhouse, **a learned policy that corrects an existing rule
controller (residual RL) beats properly tuned classical control on every objective without
losing crops**. **Structuring that policy around the rig's physical mechanisms
(Mechanism-Informed Graph, MIG)** should keep the performance while adding three things:
- faster learning;
- faithful, auditable decisions;
- better transfer to new rigs and conditions.

## 2. Problem

- **Plant.** A simulator of the Dhulikhel sunlit lettuce greenhouse:
  - 9 on/off actuators: pH up/down, EC up, inlet and exhaust fans, grow light, heater, water top-up, evaporative cooler.
  - Sensors: air (CO2, humidity, temperature, light), reservoir (pH, EC, water temperature, volume) and a top-down camera (canopy area, greenness, health, tipburn).
  - 15-minute control steps over a 35-day crop cycle, driven by real ERA5 weather. The last year of the record is held out.
- **Objectives** (per plant, per cycle, no currency):

  | Objective | Unit | Sense |
  |---|---|---|
  | Marketable yield | g | maximise |
  | Quality Q | 0–1 | maximise (top priority) |
  | Energy | kWh | minimise |
  | Resources | relative units | minimise |

  - **Crop loss is a hard constraint.**
  - Objectives are normalised by the default rules' result at the same site (`SCALE`), so a weight vector means the same trade-off anywhere after one calibration run.
- **Physical bottleneck.** Heat bolting in the hot season caps quality, so hot-season climate control decides the ranking.

## 3. Research questions and hypotheses

| | Question | Hypothesis | Evidence | Status |
|---|---|---|---|---|
| **RQ1** | What is the trade-off between the four objectives, and where should we operate? | A Pareto-optimal point exists that beats the default rules on all four objectives | Stage 1 front, choice of w\* | ✅ Confirmed: w\* beats the rules on all four; two retrained seeds reproduce it |
| **RQ2** | Does RL beat *properly tuned* classical control? | Residual RL > tuned rules ≈ tuned PID > pure RL | Stage 2 benchmark + PID baselines | 🟡 MLP residual 1.760 > tuned PID 1.714 > every other method; a modest margin, with different trade-offs (RL: +95 g yield; PID: 35 % less energy) |
| **RQ3** | Does adding a domain graph to the policy help? | A naive causal GNN does not, and the failure modes can be diagnosed | Naive-GNN ablations, saliency, attention, learning curves | ✅ Confirmed as a diagnostic result (§5, Stage 2b) |
| **RQ4** | Does a mechanism-informed graph fix the diagnosed failures? | MIG ≥ MLP residual on performance; > on sample efficiency and mechanism locality | Stage 3: 7 arms, validation curves, locality, chatter | ⏳ Pilot passed (G1); full study next |
| **RQ5** | Which methods hold up beyond the training distribution (rig scale, physics, sensors, faults, sites), and does adversarial training help? | Residual methods degrade gracefully; MIG transfers better across scales; RARL + wide DR > wide DR > nominal | Stage 4A stress suite, 4B robust training | 📋 Designed |

### Three co-equal evaluation axes

1. **Control performance:** the four objectives, crop-loss rate, bolting.
2. **Sample efficiency:** validation-curve score at 125k, 250k, 500k, 1M, 1.5M and 2M steps.
3. **Auditability and deployability:**
   - *Mechanism locality*: the share of each actuator's input-gradient saliency that falls on the variables it physically changes. Chance, under uniform saliency, is about 0.16.
   - *Chatter*: relay on/off switches per day for the fans, heater, lamp and cooler.

## 4. Protocol invariants

1. **One reward.** w\* is fixed after Stage 1. No method gets its own Pareto sweep.
2. **Equal budgets.**
   - Every learner: 2M steps, 3 seeds, the same PPO hyperparameters.
   - Every learner, at training and evaluation: the same safety shield and the same ±15 % domain randomisation on 10 physics parameters.
3. **Crop loss is infeasible.** Evaluation marks any lost crop as infeasible. Training applies a fixed penalty (`CROP_LOSS_PENALTY = 3.0` normalised units) on the step the crop dies.
4. **Money-free.** Energy is in kWh and consumables in relative resource units, both relative to the rules at the same site.
5. **Selection versus reporting.** Model and design choices use training-year validation scenarios. The held-out year is for reporting only. *Deviations are listed in §6.*
6. **Every claim is a number.** Report the spread over seeds, and give the chance level for each auditability metric.

## 5. Stage map

| Stage | Purpose | Status | Key result so far |
|---|---|---|---|
| **1 Reward selection** | RQ1 | ✅ | 15 fixed-weight residual PPO runs plus 73 rule settings. w\* = (0.15 yield, 0.55 quality, 0.15 energy, 0.15 resources). RL front hypervolume 13.4 vs 5.9 for tuned rules |
| **2 Benchmark** | RQ2, RQ3 | ✅ (PID pending) | MLP residual: score 1.760 ± 0.004, 316 g, Q 0.94, 7.3 kWh, 11.8 units (default rules: 285 g, Q 0.84, 11.0 kWh, 52.4 units). Pure PPO is the weakest learner (1.27). Naive GNN 1.56, below its own ablations and below random edges |
| **2b Diagnostics** | RQ3 mechanism | ✅ | See the list below this table |
| **3 MIG study** | RQ4 | ⏳ 300k-step pilot | 7 arms × 3 seeds with validation curves (see below) |
| **3b Completion** | RQ2, axis 3 | ⏳ | See the list below this table |
| **4A Stress tests** | RQ5, zero-shot | 📋 | See below |
| **4B Robust training** | RQ5, training | 📋 | See below |

**Stage 2b, diagnosed failure modes of the naive GNN:**
1. A single input projection shared by every node, so the 10-feature camera/plant node supplies about 55 % of every actuator's saliency.
2. Near-uniform attention.
3. Actor and critic share the graph encoder.
4. A training plateau by mid-training, so more steps would not help.

**Stage 3b, completing the benchmark:**
- PID baselines, both pending:
  - *SIMC*: step-test identification, then SIMC gains.
  - *SIMC + CMA-ES*: the SIMC gains refined against w\* on a training year.
- Chatter replay of all benchmark models.
- Mechanism locality.
- First numbers:
  - The default rules switch relays 66 times a day; the lamp alone switches 27 times a day.
  - Locality is near chance for the MLP residual (0.15) and the naive GNN residual (0.20).

### Model roles (as they appear in the paper)

| Role | Models |
|---|---|
| Classical control | Rules (default, tuned, privileged), PID (SIMC), PID (SIMC + CMA-ES) |
| Pure deep RL | PPO (MLP), Recurrent PPO, SAC |
| Residual / structured RL | **MLP residual** (unstructured reference), BC + PPO |
| Naive causal GNN (diagnostic) | Naive GNN, its trend, reverse-message, readout and random-edge variants, Naive GNN residual |
| **MIG (proposed)** | MIG-DAG, MIG-cyclic |
| MIG controls and ablations | Random edges (same count), complete graph, no messages, shared critic |

### MIG: each component answers one diagnosed failure

| Diagnosed failure | MIG component |
|---|---|
| Shared input projection, hub (camera) domination | Per-node encoders (own weights per node) |
| Near-uniform attention, hub over-mixing | Messages typed by mechanism, averaged over in-neighbours, with a gated (GRU) update (see below) |
| Actor–critic interference | Decoupled critic: an MLP on the raw observation |
| Unclear role of feedback loops | Topology is the experiment: **DAG** vs **cyclic** (see below) |

**Mechanism types for messages:** actuation, exogenous forcing, physics, crop response, crop feedback.

**The two topologies:**
- **DAG:** crop-feedback edges are removed. One forward sweep runs cause → effect; one backward sweep runs effect → cause, so each actuator hears about what it can change.
- **Cyclic:** the full causal graph including the feedback loops, with 3 synchronous rounds.

All MIG arms are residual over the rules.

### Stage 4A: stress tests (trained policies, no retraining)

**Methods:**
- **Classical:** default rules, tuned rules, tuned PID.
- **Residual RL:** MLP residual, the frozen MIG, Naive GNN residual.
- **Pure RL:** Recurrent PPO.

| Family | Conditions |
|---|---|
| Scale | Greenhouse ×0.5, ×2, ×4 (area, volume, cover); 12, 24, 48 or 96 plants; reservoir 30–240 L. Each with actuators **scaled with the rig** (a properly sized new site) and **not scaled** (an under-sized retrofit) |
| Physics beyond training | Domain randomisation ±30 % and ±50 %; single-factor extremes: leaky cover, low transmission, half fan capacity, clogged cooler pad, weak nutrient buffer |
| Sensors | Noise ×2 and ×4; pH and EC probe drift; stuck temperature sensor; camera dropout |
| Actuator faults | Fan failure; weaker heater; dosing pulse ±30 % |
| Climate and site | Weather +2 °C; weather from 1–2 other Nepali sites (one hot lowland, one cool high-altitude) |

**Metrics, per condition:**
- w\* score retained relative to nominal.
- Crop-loss rate.
- Quality and bolting.
- Chatter.
- **Margin over the rules at the same condition.** This is the fair comparison when the rig itself changes.

### Stage 4B: robust training, on the best graph-free (MLP residual) and graph (MIG) policies

| Arm | Method |
|---|---|
| `*_dr_wide` | Wide domain randomisation (±40 %, plus rig-scale randomisation): the standard robust-RL baseline |
| `*_rarl` | RARL (Pinto et al. 2017): an adversary PPO applies disturbances within a budget, trained in zero-sum alternation (adversary actions below) |
| `*_rarl_dr` | RARL plus wide DR |

**RARL adversary actions:**
- extra heat or moisture load;
- ventilation leak;
- nutrient-uptake and pH-drift multipliers;
- sensor bias on temperature, pH and EC.

**Adversary budget:**
- The budget ε is capped, and the crop-loss penalty still applies, so the adversary cannot win by physically implausible forcing.
- Before the full runs, a one-seed sweep tests a small and a medium ε.

All 4B arms are then evaluated on the full 4A suite.

**Infrastructure to build before Stage 4:**
1. A consistent rig-scaling function covering area, volume, cover, plants, reservoir, dosing pulse and actuator capacities.
2. A fault and sensor-shift wrapper.
3. Disturbance inputs in the dynamics, plus an alternating RARL trainer.
4. Weather downloads for the extra sites.

### Compute (one 8-core laptop with an RTX 3050)

| Work | Approx. |
|---|---|
| Stage 3 (21 runs, 4 in parallel) | ~11 h |
| Chatter replay of Stage 2 | ~2 h on one process |
| Stage 4A | ~4–5 h on 4 processes |
| Stage 4B | ~30 machine-h, ~9–10 h wall clock |

## 6. Protocol audit: deviations and how each is handled

| # | Deviation | Risk | Handling |
|---|---|---|---|
| 1 | **w\* was selected on held-out-year results** (front points were scored on the test scenarios) | Reward choice fitted to the test year | Every method shares w\*, so the *ranking* is unaffected. Re-score the front on the validation scenarios and report whether the same w\* is selected |
| 2 | **`rules_tuned` was selected on the held-out year** | Rules baseline flattered | Re-select on training-year scenarios (cheap). Until then, disclose it: it makes RL's margin conservative |
| 3 | **The MIG design was motivated by diagnostics on held-out scenarios** | Post-hoc design fitted to the test year | MIG variants are compared on validation curves only. The held-out year is scored once, after the design is frozen. Stage 4 sites and OOD conditions are the untouched test |
| 4 | Validation scenarios use a training year (different dates and seeds, same weather) | Weak validation signal | Acceptable for selection. Generalisation evidence comes from Stage 4 |
| 5 | 3 seeds per arm | Close ranks (benchmark ranks 3–8) are not separable | Report IQM with bootstrap CIs and probability of improvement. Raise the headline comparison (MIG vs MLP residual) to 5 seeds if it is close |
| 6 | "MLP residual leans on previous actions, so it chatters less" | Correlation presented as mechanism | Keep it only if chatter and saliency agree across all arms. Otherwise drop it |
| 7 | Chatter was not logged in Stage 2 | Missing metric | `experiments/chatter.py` replays saved models; it reproduces the benchmark scores exactly |
| 8 | The default rules chatter (the lamp flickers around the LDR threshold) | Rules baseline looks weak for a fixable reason | Report as is (it is the deployed firmware's behaviour); optionally add a deadband variant to the tuned rules |

### Pre-registration (before Stage 4)

Commit a frozen specification before any Stage 4 run. It covers:
- the chosen MIG variant (by validation curve);
- the Stage 4 conditions;
- the metrics;
- the success criteria for RQ5.

Stage 4 is the only evaluation nothing has touched, so its credibility depends on this freeze.

## 7. Contributions (paper outline)

1. **Problem and reward:** a money-free, portable multi-objective formulation. Weights are chosen once from a Pareto front and normalised against the site's own rules. Hot-season bolting is the physical bottleneck.
2. **Control benchmark:** residual RL beats properly tuned classical control (rule grid; identified, SIMC- and CMA-ES-tuned PID) and pure RL under one fixed reward.
   - The hot-season trace shows the mechanism: the policy starts evaporative cooling before noon and holds 24–25 °C.
   - The result: bolting falls from 15 % to 1–3 %.
3. **Why naive causal GNNs fail:** hub domination, uniform attention, actor–critic interference, early plateau. Attention looks plausible while the gradients are unfaithful to the physics.
4. **MIG:** each component addresses one diagnosed failure, tested against controls for structure, prior, message passing and critic coupling.
5. **Auditability and deployment:** mechanism locality and chatter as first-class metrics.
6. **Robustness:** zero-shot transfer across rig scales, faults and sites, and RARL vs domain randomisation, for graph-based and graph-free policies.

## 8. Decision gates

| Gate | When | Decision |
|---|---|---|
| G1 ✅ | 300k-step pilot | Passed. Validation score at 125k / 250k / 300k: MLP 1.508 / 1.590 / 1.572; MIG-cyclic 1.387 / 1.539 / 1.584; MIG-DAG 1.361 / 1.532 / 1.524 (seed 0). MIG starts slower and catches up by 300k |
| G2 | After Stage 3 | Choose MIG-DAG or MIG-cyclic **on validation curves only**, freeze, and score the held-out year once |
| G3 | Before writing Stage 2 and 3 results | Re-select `rules_tuned` on training years (§6 #2); re-score the front on validation (§6 #1); compute IQM and CIs |
| G4 | Before Stage 4 | Commit the pre-registration; build the scaling, fault and RARL infrastructure |
| G5 | After Stage 4 | Report robustness; no design changes after this point |

## 9. Where things live

| What | Where |
|---|---|
| Simulator | `hydroponics_env/` |
| Arms (all stages) | `experiments/registry.py` |
| MIG policy | `experiments/policies/mig.py` |
| Naive GNN | `experiments/policies/graph.py` |
| PID controller / tuning | `controllers.py` (`PIDController`), `experiments/pid.py` → `results/benchmark/pid/tuning.md` |
| Chatter replay | `experiments/chatter.py` |
| Paper figures | `experiments/paper.py` → `results/paper/` |
| Reward choice | `results/reward/selected.json` |
| Benchmark table | `results/benchmark/benchmark.md` |
