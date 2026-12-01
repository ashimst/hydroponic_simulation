# Outsourcing compute to Kaggle

You can spread the experiments over several Kaggle accounts, or several people. Each person runs **one numbered part** in a notebook and sends back **one zip**.

| File | What it is |
|---|---|
| `kaggle_run_part.ipynb` | The notebook to upload to Kaggle. You only change `PART` |
| `parts.json` | Which tasks belong to each part, grouped into batches |
| `selected.json` | The frozen reward weights w\*. Every run uses them |
| `run_part.py` | Does the actual work inside the notebook. You can also run it locally |
| `merge_results.py` | Merges the returned zips into `results/` |
| `incoming/` | Drop the returned zips here |

## For the project owner

1. **Push the code first.** The notebook clones `https://github.com/ashimst/hydroponic_simulation` (branch `main` by default). It must contain:
   - `experiments/`, `hydroponics_env/`, `controllers.py`;
   - `data/weather/dhulikhel_hourly.csv`;
   - this `outsourcing/` folder.

   If the repo is private, each helper adds a Kaggle secret named `GITHUB_TOKEN`: a fine-grained token with read access. The secret is set under Add-ons → Secrets in the notebook editor.
2. **Hand out part numbers** from the table below, one per person or Kaggle account.
3. **Collect the zips** into `outsourcing/incoming/`, then run:
   ```bash
   python outsourcing/merge_results.py
   ```
   Finished tasks are copied into `results/`. Tasks already present locally are skipped. Unfinished tasks are listed, so you can rerun just that part.

## For a helper (about 2 minutes of clicking)

1. On kaggle.com: **Create → New Notebook → File → Import Notebook**, and pick `kaggle_run_part.ipynb`.
2. In the first code cell, set `PART = <your number>`.
3. In the right panel, under **Session options**:
   - **Accelerator:** GPU T4 x2 (or P100).
   - **Internet:** On.
4. Click **Save Version → Save & Run All (Commit) → Save**. You can close the tab; the run continues in the background, for up to about 11 h.
5. When it finishes, open the version, go to the **Output** tab, download `hydro_<batch>_part<N>.zip` and send it back.

**To check your setup first**, set `SMOKE = True`. A smoke run takes about 1 minute and produces no real results. Then set it back to `False` and commit the version again.

**Kaggle limits:** a free account gets about 30 GPU hours per week. A run longer than 12 h is cut off. The notebook stops unfinished tasks at 11 h and still saves the finished ones.

## Parts

### Batch `stage3`: mechanism-informed graph study (21 tasks)

Run these only after the 300k-step pilot passes. This is gate G1 in `RESEARCH_DESIGN.md`.

Each part is **one seed of one arm**. It gets the whole Kaggle machine: 4 CPU cores for 8 parallel greenhouse simulators, plus the GPU for the network updates.

| Parts | Arm (seeds 0, 1, 2) | Role | Approx. time per part on Kaggle |
|---|---|---|---|
| 1, 2, 3 | `mig_dag` | **Core**: proposed, acyclic causal graph | 2–3 h |
| 4, 5, 6 | `mig_cyclic` | **Core**: proposed, causal graph with feedback loops | 1.5–2.5 h |
| 7, 8, 9 | `mlp_residual_curve` | **Core**: reference (the benchmark winner) | ~1 h |
| 10, 11, 12 | `mig_random` | Control: random edges | 1.5–2.5 h |
| 13, 14, 15 | `mig_full` | Control: complete graph (no prior) | 1.5–2.5 h |
| 16, 17, 18 | `mig_none` | Control: no message passing | 1–2 h |
| 19, 20, 21 | `mig_dag_shared` | Ablation: shared critic | 2–3 h |

**Hand out parts 1–9 first.** They alone answer the main question (does MIG match the MLP and learn faster?). Parts 10–21 explain why.

**Where the times come from.** They are measured on the project laptop: the whole run, including evaluation, takes about 1.6 h for DAG, 1.2 h for cyclic and 0.6 h for the MLP. Kaggle's CPUs are slower, so the table adds margin. The first returned zip records the real duration in its manifest.

**Faster settings used per part:**
- **Hybrid devices:** experience is collected on the CPU, network updates run on the GPU.
- **Parallel greenhouses:** the 8 greenhouse simulators run in separate processes.
- **Leaner graph computation:** each DAG sweep updates only its own level's nodes.
- **CPU evaluation.**

None of these changes the algorithm or the results.

To add a batch later (e.g. the Stage 4 stress tests), add it to `parts.json`. The notebook doesn't change.

## Reproducibility

Each zip carries a `manifest.json` recording:
- the git commit the code ran at;
- the host;
- each task's status and duration.

To make sure every helper runs identical code, set `BRANCH` in the notebook to a commit hash rather than `main`.
