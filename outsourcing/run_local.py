"""Run the parts of a batch that nobody has delivered yet, on this machine.

    python outsourcing/run_local.py --batch s1_front [--order 15-1] [--parallel 1] [--jobs 4]

Before starting each task it merges any zips dropped into outsourcing/incoming/ and skips
tasks whose done.json already exists, so parts finished elsewhere meanwhile are never rerun.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def parse_order(spec, parts):
    numbers = sorted(int(k) for k in parts if not k.startswith("_"))
    if not spec:
        return numbers
    out = []
    for chunk in spec.split(","):
        a, _, b = chunk.partition("-")
        a, b = int(a), int(b or a)
        out += list(range(a, b + 1)) if a <= b else list(range(a, b - 1, -1))
    return [p for p in out if str(p) in parts]


def merge_incoming():
    if list((REPO / "outsourcing" / "incoming").glob("*.zip")):
        subprocess.run([sys.executable, str(REPO / "outsourcing" / "merge_results.py")], cwd=REPO)


def main(argv=None):
    from experiments.tasks import is_done, task_id
    sys.path.insert(0, str(REPO / "outsourcing"))
    from run_part import command
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--order", default="")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4, help="processes inside CPU-heavy tasks")
    a = ap.parse_args(argv)
    parts = json.loads((REPO / "outsourcing" / "parts.json").read_text(encoding="utf-8"))[a.batch]
    queue = [(p, t) for p in parse_order(a.order, parts) for t in parts[str(p)]]
    env = dict(os.environ, HYDRO_THREADS="2", HYDRO_SUBPROC="0", PYTHONUNBUFFERED="1")
    logs = REPO / "results" / "logs" / f"{a.batch}_local"
    logs.mkdir(parents=True, exist_ok=True)
    running = {}
    while queue or running:
        for key, (proc, fh, t) in list(running.items()):
            if proc.poll() is not None:
                fh.close()
                del running[key]
                print(time.strftime("%H:%M"), f"part {key[0]} {key[1]}:",
                      "done" if is_done(t) else f"FAILED (exit {proc.returncode})", flush=True)
        while queue and len(running) < a.parallel:
            merge_incoming()
            part, t = queue.pop(0)
            tid = task_id(t)
            if is_done(t):
                print(time.strftime("%H:%M"), f"part {part} {tid}: already done, skipped", flush=True)
                continue
            fh = open(logs / f"part{part}_{tid.replace('=', '-')}.log", "w")
            proc = subprocess.Popen(command(t, False, a.jobs), cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, env=env)
            running[(part, tid)] = (proc, fh, t)
            print(time.strftime("%H:%M"), f"part {part} {tid}: started", flush=True)
        time.sleep(30)
    merge_incoming()
    print(time.strftime("%H:%M"), "queue empty", flush=True)


if __name__ == "__main__":
    main()
