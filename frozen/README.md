# frozen/

Inputs fixed between stages and committed at the `env-1.0` tag. Every result records the hash of each file here that existed when it ran (`experiments/version.py`). The merge step rejects a result whose inputs changed since.

| File | Written by | Used by |
|---|---|---|
| `scale.json` | `freeze scale` (from task `calibrate`) | `objectives.SCALE`: normalises every objective |
| `pid_simc.json` | `freeze pid_simc` (from task `identify`) | `pid_simc` baseline; starting point of every PID front tuning |
| `wstar.json` | `select-w` (from the `s1_front` batch) | `objectives.DEFAULT_WEIGHTS` = w\*, plus the two alternative preferences |
| `pid_tuned.json`, `pid_alt1.json`, `pid_alt2.json` | `select-w` | PID baselines at w\* and at the alternatives |
| `rules_tuned.json` | `freeze rules_tuned` (from task `tune_rules`) | `rules_tuned` baseline and the residual learners' base firmware |
| `graphs/mechanism.json`, `graphs/causal_sim.json`, `graphs/causal_data.json` | `python -m experiments graphs mechanism / causal_sim / causal_data` | The graph sources: mechanism-informed (handcrafted), simulator causal, data-derived causal (masks of the graph policies) |
| `hyper.json` | `select-hyper` (from the `s2_tune` batch) | Stage 3 and 5 hyperparameters per learner family |
| `power.json` | `select-hyper` (gate G2) | n_A (tier-A seeds) and the non-inferiority margin δ |

Never edit these by hand. To change one, rerun the step that writes it. Results that used the old file will then be rejected when merged, as they should be.
