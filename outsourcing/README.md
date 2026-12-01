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

| Part | Tasks (3 run side by side) | Approx. time on Kaggle |
|---|---|---|
| 1 | `mig_dag`, seeds 0, 1, 2 | 4–6 h |
| 2 | `mig_cyclic`, seeds 0, 1, 2 | 3–5 h |
| 3 | `mig_random`, seeds 0, 1, 2 | 3–5 h |
| 4 | `mig_full`, seeds 0, 1, 2 | 3–5 h |
| 5 | `mig_none`, seeds 0, 1, 2 | 2–4 h |
| 6 | `mig_dag_shared`, seeds 0, 1, 2 | 4–6 h |
| 7 | `mlp_residual_curve`, seeds 0, 1, 2 | 1.5–3 h |

These times are estimates; the first finished part will calibrate them.

To add a batch later (e.g. the Stage 4 stress tests), add it to `parts.json`. The notebook doesn't change.

## Reproducibility

Each zip carries a `manifest.json` recording:
- the git commit the code ran at;
- the host;
- each task's status and duration.

To make sure every helper runs identical code, set `BRANCH` in the notebook to a commit hash rather than `main`.
