"""Run one numbered part of a batch and zip its results (used by the Kaggle notebook).

    python outsourcing/run_part.py --batch s1_front --part 3            # real run
    python outsourcing/run_part.py --batch s1_front --part 3 --smoke    # 1-minute check

* A part is a list of tasks (``{"verb": ..., "args": {...}}``, see experiments/tasks.py);
  each runs as ``python -m experiments task <verb> key=value ...``.
* ``--parallel`` tasks run at once (default 1: the task gets the whole machine; CPU-heavy
  verbs such as front / tune_rules / baseline also use ``--jobs`` processes internally).
* The zip is rewritten every time a task finishes, so finished tasks survive even if the
  session is cut short; a time budget stops unfinished tasks before the platform limit.
* The zip holds this part's task folders (repo-relative paths), the task logs and a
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
sys.path.insert(0, str(REPO))


def load_part(batch: str, part: int):
    parts = json.loads((HERE / "parts.json").read_text(encoding="utf-8"))
    if batch not in parts:
        raise SystemExit(f"unknown batch {batch!r}; choose from {[b for b in parts if not b.startswith('_')]}")
    numbers = sorted(int(k) for k in parts[batch] if not k.startswith("_"))
    if str(part) not in parts[batch]:
        raise SystemExit(f"batch {batch} has parts {numbers}; got {part}")
    return parts[batch][str(part)]


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def command(task, smoke, jobs):
    args = [f"{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in task.get("args", {}).items()]
    return ([sys.executable, "-m", "experiments", "task", task["verb"], *args, "--jobs", str(jobs)]
            + (["--smoke"] if smoke else []))


def write_zip(zip_path: Path, manifest: dict, folders: list[Path], log_dir: Path):
    tmp = zip_path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
        for folder in folders:
            if folder.exists():
                for f in folder.rglob("*"):
                    if f.is_file() and "tb" not in f.relative_to(folder).parts:
                        z.write(f, f.relative_to(REPO).as_posix())
        for f in log_dir.glob("*.log"):
            z.write(f, f.relative_to(REPO).as_posix())
    shutil.move(str(tmp), str(zip_path))


def main(argv=None):
    from experiments.tasks import out_dir, task_id
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--parallel", type=int, default=1, help="tasks at once")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4, help="processes inside CPU-heavy tasks")
    ap.add_argument("--hours", type=float, default=11.0, help="stop unfinished tasks after this long")
    ap.add_argument("--out", default=str(REPO), help="folder for the zip (Kaggle: /kaggle/working)")
    ap.add_argument("--smoke", action="store_true", help="tiny budget, to check the setup")
    a = ap.parse_args(argv)

    tasks = load_part(a.batch, a.part)
    log_dir = REPO / "results" / "logs" / f"{a.batch}_part{a.part}"
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = "smoke_" if a.smoke else ""
    zip_path = Path(a.out) / f"hydro_{tag}{a.batch}_part{a.part}.zip"
    folders = [out_dir(t, a.smoke) for t in tasks]
    manifest = {"batch": a.batch, "part": a.part, "smoke": a.smoke, "git_commit": git_commit(),
                "host": platform.node(), "started_utc": datetime.now(timezone.utc).isoformat(),
                "tasks": [{"task": t, "id": task_id(t), "status": "queued"} for t in tasks]}
    one = a.parallel == 1 or len(tasks) == 1
    jobs = max(1, a.jobs // a.parallel)
    env = dict(os.environ, PYTHONUNBUFFERED="1",
               HYDRO_THREADS=os.environ.get("HYDRO_THREADS", "2" if one else "1"),
               HYDRO_SUBPROC=os.environ.get("HYDRO_SUBPROC", "1" if one else "0"))
    queue, running, t0 = list(range(len(tasks))), {}, time.time()
    print(f"part {a.part} of {a.batch}: {len(tasks)} task(s), {a.parallel} at a time, {jobs} job(s) each, "
          f"budget {a.hours} h")

    while queue or running:
        while queue and len(running) < a.parallel:
            i = queue.pop(0)
            log = open(log_dir / f"{task_id(tasks[i]).replace('=', '-')}.log", "w")
            proc = subprocess.Popen(command(tasks[i], a.smoke, jobs), cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                    env=env)
            running[i] = (proc, log, time.time())
            manifest["tasks"][i]["status"] = "running"
            print(f"  started {task_id(tasks[i])}")
        time.sleep(5 if a.smoke else 30)
        for i, (proc, log, ts) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            ok = proc.returncode == 0 and (folders[i] / "done.json").exists()
            manifest["tasks"][i].update(status="done" if ok else "failed", minutes=round((time.time() - ts) / 60, 1))
            del running[i]
            print(f"  {'finished' if ok else 'FAILED'} {task_id(tasks[i])} after {manifest['tasks'][i]['minutes']} min")
            write_zip(zip_path, manifest, folders, log_dir)
        if time.time() - t0 > a.hours * 3600 and running:
            print("time budget reached: stopping unfinished tasks")
            for i, (proc, log, ts) in running.items():
                proc.kill()
                log.close()
                manifest["tasks"][i]["status"] = "stopped (time budget)"
            running.clear()
            for i in queue:
                manifest["tasks"][i]["status"] = "not started (time budget)"
            queue.clear()

    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_zip(zip_path, manifest, folders, log_dir)
    done = sum(t["status"] == "done" for t in manifest["tasks"])
    print(f"\n{done}/{len(tasks)} task(s) done -> {zip_path}")
    for t in manifest["tasks"]:
        print(f"  {t['id']}: {t['status']}")
    return 0 if done == len(tasks) else 1


if __name__ == "__main__":
    sys.exit(main())
