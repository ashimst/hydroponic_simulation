"""Run one numbered part of a batch and zip its results (used by the Kaggle notebook).

    python outsourcing/run_part.py --batch stage3 --part 1            # real run
    python outsourcing/run_part.py --batch stage3 --part 1 --smoke    # 1-minute check

* Tasks of the part run in parallel as separate processes (``python -m experiments run``).
* The zip is rewritten every time a task finishes, so finished tasks survive even if the
  session is cut short; a time budget stops unfinished tasks before the platform limit.
* The zip holds only this part's task folders (repo-relative paths), the task logs and a
  manifest.json. Merge it locally with ``python outsourcing/merge_results.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "outsourcing"


def load_part(batch: str, part: int):
    parts = json.loads((HERE / "parts.json").read_text(encoding="utf-8"))
    if batch not in parts:
        raise SystemExit(f"unknown batch {batch!r}; choose from {[b for b in parts if not b.startswith('_')]}")
    numbers = sorted(int(k) for k in parts[batch] if not k.startswith("_"))
    if str(part) not in parts[batch]:
        raise SystemExit(f"batch {batch} has parts {numbers}; got {part}")
    return [(a, int(s)) for a, s in parts[batch][str(part)]]


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def task_folder(results_root: Path, arm: str, seed: int) -> Path:
    sys.path.insert(0, str(REPO))
    from experiments import registry
    return results_root / registry.get(arm).stage / arm / f"seed_{seed}"


def write_zip(zip_path: Path, manifest: dict, results_root: Path, log_dir: Path):
    tmp = zip_path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
        for t in manifest["tasks"]:
            folder = task_folder(results_root, t["arm"], t["seed"])
            if folder.exists():
                for f in folder.rglob("*"):
                    if f.is_file() and "tb" not in f.relative_to(folder).parts:     # tensorboard is bulky
                        z.write(f, f.relative_to(REPO).as_posix())
        for f in log_dir.glob("*.log"):
            z.write(f, f.relative_to(REPO).as_posix())
    shutil.move(str(tmp), str(zip_path))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--parallel", type=int, default=1, help="tasks at once (1 = the task gets every core)")
    ap.add_argument("--hours", type=float, default=11.0, help="stop unfinished tasks after this long")
    ap.add_argument("--out", default=str(REPO), help="folder for the zip (Kaggle: /kaggle/working)")
    ap.add_argument("--smoke", action="store_true", help="tiny budget, to check the setup")
    a = ap.parse_args(argv)

    tasks = load_part(a.batch, a.part)
    results_root = REPO / "results" / ("smoke" if a.smoke else "")
    reward = results_root / "reward"
    reward.mkdir(parents=True, exist_ok=True)
    if not (reward / "selected.json").exists():                      # frozen w*, shipped with the code
        shutil.copy(HERE / "selected.json", reward / "selected.json")
    log_dir = REPO / "results" / "logs" / f"{a.batch}_part{a.part}"
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = "smoke_" if a.smoke else ""
    zip_path = Path(a.out) / f"hydro_{tag}{a.batch}_part{a.part}.zip"

    manifest = {"batch": a.batch, "part": a.part, "smoke": a.smoke, "git_commit": git_commit(),
                "host": platform.node(), "started_utc": datetime.now(timezone.utc).isoformat(),
                "tasks": [{"arm": arm, "seed": s, "status": "queued"} for arm, s in tasks]}
    one = a.parallel == 1 or len(tasks) == 1
    env = dict(os.environ, PYTHONUNBUFFERED="1",
               HYDRO_THREADS=os.environ.get("HYDRO_THREADS", "2" if one else "1"),
               HYDRO_SUBPROC=os.environ.get("HYDRO_SUBPROC", "1" if one else "0"))   # parallel envs if alone
    queue, running, t0 = list(range(len(tasks))), {}, time.time()
    print(f"part {a.part} of {a.batch}: {len(tasks)} task(s), {a.parallel} at a time, budget {a.hours} h")

    while queue or running:
        while queue and len(running) < a.parallel:
            i = queue.pop(0)
            arm, seed = tasks[i]
            cmd = [sys.executable, "-m", "experiments", "run", arm, "--seeds", str(seed)] + (["--smoke"] if a.smoke else [])
            log = open(log_dir / f"{arm}_seed{seed}.log", "w")
            running[i] = (subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env), log, time.time())
            manifest["tasks"][i].update(status="running")
            print(f"  started {arm} seed {seed}")
        time.sleep(5 if a.smoke else 60)
        for i, (proc, log, ts) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            arm, seed = tasks[i]
            ok = proc.returncode == 0 and (task_folder(results_root, arm, seed) / "eval.json").exists()
            manifest["tasks"][i].update(status="done" if ok else "failed", minutes=round((time.time() - ts) / 60, 1))
            del running[i]
            print(f"  {'finished' if ok else 'FAILED'} {arm} seed {seed} after {manifest['tasks'][i]['minutes']} min")
            write_zip(zip_path, manifest, results_root, log_dir)
        if time.time() - t0 > a.hours * 3600 and running:
            print("time budget reached: stopping unfinished tasks")
            for i, (proc, log, ts) in running.items():
                proc.kill()
                log.close()
                manifest["tasks"][i].update(status="stopped (time budget)")
            running.clear()
            for i in queue:
                manifest["tasks"][i].update(status="not started (time budget)")
            queue.clear()
        elapsed = (time.time() - t0) / 3600
        if running and int(time.time() - t0) % 900 < (5 if a.smoke else 60):
            print(f"  ... {elapsed:.1f} h elapsed; running: {[tasks[i] for i in running]}")

    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_zip(zip_path, manifest, results_root, log_dir)
    done = sum(t["status"] == "done" for t in manifest["tasks"])
    print(f"\n{done}/{len(tasks)} task(s) done -> {zip_path}")
    for t in manifest["tasks"]:
        print(f"  {t['arm']:20s} seed {t['seed']}: {t['status']}")
    return 0 if done == len(tasks) else 1


if __name__ == "__main__":
    sys.exit(main())
