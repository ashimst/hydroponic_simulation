# The study: choose the reward once, then benchmark everything with it

## Why two stages

The four objectives (yield, quality, energy, resources) conflict:
- Night lighting adds yield but causes tipburn.
- Heating saves winter crops, and evaporative cooling cuts summer bolting, but both cost energy (the cooler also uses water).
- Extra dosing costs resources.

Any single set of reward weights picks a point on that trade-off without saying so. So the weights are chosen explicitly, once, from a Pareto front. Every method is then compared under that same reward.

## Stage 1: reward selection (`stage=reward`, run once, about 3 h on one laptop)

| Arm | What it does | Seeds |
|---|---|---|
| `front_00` .. `front_14` | One residual PPO (MLP) run per preference w, each trained with the fixed reward w · objectives for 2M steps. The 15 preferences are 4 single-objective emphases, balanced, 6 pairs and 4 quality-heavy points. | 0 |
| `rules_grid` | The rule controller over 72 setpoint combinations (heater × lamp window × EC target × cooler threshold), plus the defaults. This is the tuned-rules front. | 0 |
| `validate_wstar` | w\* retrained on new seeds. The selected point should reproduce. | 1, 2 |

**Why one run per preference.** The first design trained a single preference-conditioned agent: w was sampled each episode and appended to the observation. It collapsed. All 15 preferences gave the same behaviour (yield 214–232 g, Q 0.71–0.74), while three fixed-weight runs at the corners differed widely (yield 107–322 g, Q 0.65–0.74, electricity use varying fourfold). The conditioned results are kept in `results/superseded/`.

Then `python -m experiments select-reward` does the following:
1. Collects one point per finished `front_NN` run. A point is feasible only if no crop is lost in any scenario.
2. Takes the non-dominated feasible points with quality ≥ the default rules' quality.
3. Prefers the points that beat the default rules on all four objectives (a Pareto improvement).
4. From those, picks the largest average normalised gain over the default rules. This is unitless and uses no prices.
5. Writes `results/reward/selected.json` and two plots, `front_pairs.png` and `front_parallel.png`.

`--arm front_NN` overrides the choice; the reason is recorded.

`selected.json` contains:
- w\*, its operating point, and its mean gain over the default rules.
- w\* in physical units, e.g. "1 g of lettuce is worth x kWh", "y resource units", "0.1 quality = z g".
- Hypervolume of the RL front against the tuned-rules front.

`--q-floor` overrides the quality floor. If no point keeps every crop, the selection falls back to the best survival rate and says so.

## Stage 2: benchmark (`stage=benchmark`, every arm uses w*)

| Group | Arms |
|---|---|
| A baselines | `do_nothing`, `rule_based`, `privileged_rules`, `rules_tuned` (the best grid setpoints under w\*) |
| B standard deep RL | `ppo_mlp`, `rppo_lstm`, `sac_threshold` |
| C causal graph | `graph` (relational causal graph: actuator-node readout, bidirectional typed relations, trend features); ablations `graph_flat`, `graph_notrend`, `graph_oneway`, `graph_random` |
| D structured / safe | `mlp_residual`, `bc_ppo`, `graph_residual` |

All learners run behind the safety shield, with 2M steps and 3 seeds. `aggregate` writes `results/benchmark/benchmark.md`, `benchmark.csv` and `benchmark.png`. For each arm it reports:
- The four objectives (mean ± std over seeds).
- The w\* score.
- The feasible rate.
- Whether the arm dominates the tuned rules on all four objectives.

## Protocol

- **Weather:** the last year of the record is held out for evaluation; all other years are for training. This needs the real CSV: run `python scripts/fetch_weather.py` first. Results on synthetic weather are for testing only.
- **Scenarios:** 12 transplant dates (mid-Jan to early Nov) × 2 randomised physics draws, with a deterministic policy. The rules grid uses 12 scenarios per combination.
- **Normalisers:** `objectives.SCALE` holds the rule controller's per-cycle values (`python -m experiments calibrate`). The quality scale is 0.3, one market-grade band. Everything is per plant and relative to the rules, with no currency, so the protocol carries over to another site after one `calibrate`.
- **Observation:** the sensors, the camera (including a tipburn index), time, the previous action, and two quality cues logged from the rig's own sensors: the 24 h daily light integral and the heat dose behind bolting. Without these cues the agent could not see quality slipping.

## Running

```bash
# Stage 1 (the front runs are independent: split them over parallel terminals or machines)
python -m experiments run front --shard 1/4     # ... and 2/4, 3/4, 4/4 in three more terminals
python -m experiments run rules_grid --jobs 2
python -m experiments select-reward
python -m experiments run validate_wstar

# Stage 2
python -m experiments plan --stage benchmark --workers alice bob gpu1   # -> results/manifest.csv
python -m experiments worker --assignee alice                            # or --shard 2/3
python -m experiments status
python -m experiments aggregate
```

Tasks are idempotent: a task whose `eval.json` exists is skipped (use `--force` to redo it). Stage-2 tasks refuse to start until `results/reward/selected.json` exists. To combine results from several machines, copy each worker's `results/<stage>/<arm>/seed_<n>/` into one `results/` folder.

## Compute (one machine; `python -m experiments speedtest` refines the estimates)

| Work | Approx. |
|---|---|
| `front_00`..`front_14` | 15 × 2M steps; about 40 min each with 4 running side by side on the 8-core laptop |
| `rules_grid` | 73 × 12 episodes ≈ 0.25 h |
| `validate_wstar` | 2 × ~0.7 h |
| **Stage 1** | **≈ 3 h** for the front on 4 parallel processes, plus about 1.5 h for validation |
| **Stage 2** | 14 learner arms × 3 seeds ≈ 60 machine-h. The RecurrentPPO arm alone is about 7 h per seed. |
