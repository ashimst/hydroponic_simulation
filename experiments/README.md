# experiments/

The study. The design, claims and stages are in [`../RESEARCH_DESIGN.md`](../RESEARCH_DESIGN.md); this file maps them to code.

| Module | Role |
|---|---|
| `tasks.py` | Every unit of work is a task (verb + args) with its own output folder and `done.json`. Also the freezing steps (`freeze`, `select_w`, `select_hyper` with the power analysis) and gate G1 (`gate_g1`) |
| `batches.py` | The tasks of each stage step; `write_parts` turns a batch into outsourcing parts |
| `registry.py` | Every arm: the G1 pilot (s0), classical baselines (s1), the tuning grid (s2), tiers A/B/C (s3), robust training tier R (s5) |
| `envs.py` | The env as an arm sees it: safety shield (penalty per block, interlock), residual wrapper (sees the rules' proposal), factory |
| `evaluate.py` | Scenario sets (tune / train / val / test / hot) and the paired, per-episode evaluation |
| `agents.py` | One PPO protocol for every learner; best-validation-checkpoint selection happens in `tasks.v_train` |
| `policies/graph_structure.py` | The 20 graph nodes, graph sources (mechanism / causal_sim / causal_data / complete / self), degree-preserving rewiring, attention mask and L-hop reach |
| `graph_sources.py` | Derives and freezes the graph sources: the mechanism-informed graph (handcrafted, mapped onto the nodes), the simulator causal graph (horizon-integrated direct effects), the data-derived causal graph (PCMCI+ on rig logs), recovery study, comparison report |
| `policies/gat.py` | Graph policy: heterogeneous graph-masked GATv2 (HM-GATv2), shared actuator head, critic on the raw observation |
| `policies/masked_mlp.py` | Masked MLP with the same input→actuator dependency structure as HM-GATv2 |
| `policies/masking.py` | Logit masking of unavailable actuators, used by every learner |
| `pid.py`, `tuning.py` | PID identification + SIMC; the shared CMA-ES tuner for the PID and the rules |
| `stress.py` | Stage 4 stress families; DR-wide wrapper |
| `rarl.py` | RARL adversary on the disturbance channel |
| `g0.py`, `sensitivity.py` | G0 plausibility and actuator-value checks; Morris screening |
| `mpc.py` | Optional privileged CEM-MPC reference |
| `stats.py` | IQM, paired stratified bootstrap, probability of improvement, Holm |
| `version.py` | Version record in every result; compatibility check used by the merge step |

```bash
python -m experiments list                       # arms by stage
python -m experiments task front k=3 --jobs 4    # any task
python -m experiments run mlp_residual --seeds 0 # an arm (train or baseline)
python -m experiments graphs mechanism|causal_sim|causal_data|recovery|compare   # graph sources
python -m experiments gate g1                    # stability gate after the s0_pilot batch
python -m experiments freeze scale               # freezing steps between stages
python -m experiments select-w
python -m experiments parts s1_front             # outsourcing parts for a batch
python -m experiments status
```
