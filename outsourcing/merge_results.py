"""Merge result zips from Kaggle (or any helper) into results/.

    1. Put every downloaded hydro_*.zip in outsourcing/incoming/
    2. python outsourcing/merge_results.py            (add --force to overwrite existing runs)

A task folder that already has an eval.json locally is skipped (unless --force), so
merging the same zip twice, or two people running the same part, is harmless. Merged
zips are moved to outsourcing/incoming/merged/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INCOMING = REPO / "outsourcing" / "incoming"


def merge(zip_path: Path, force=False):
    with zipfile.ZipFile(zip_path) as z:
        manifest = json.loads(z.read("manifest.json"))
        names = z.namelist()
        print(f"{zip_path.name}: batch {manifest['batch']} part {manifest['part']} "
              f"(commit {manifest['git_commit'][:8]}, host {manifest['host']})")
        task_dirs = sorted({"/".join(n.split("/")[:4]) for n in names
                            if n.startswith("results/") and n.endswith("/eval.json")})
        for d in task_dirs:
            dest = REPO / d
            if (dest / "eval.json").exists() and not force:
                print(f"  skip  {d} (already here)")
                continue
            if dest.exists():
                shutil.rmtree(dest)
            for n in names:
                if n.startswith(d + "/"):
                    z.extract(n, REPO)
            print(f"  added {d}")
        for n in names:                                   # task logs
            if n.startswith("results/logs/"):
                z.extract(n, REPO)
        for t in manifest["tasks"]:
            if t["status"] != "done":
                print(f"  note: {t['arm']} seed {t['seed']} was '{t['status']}' -> rerun that task")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    zips = sorted(INCOMING.glob("*.zip"))
    if not zips:
        print(f"no zips in {INCOMING}")
        return
    (INCOMING / "merged").mkdir(exist_ok=True)
    for zp in zips:
        merge(zp, a.force)
        shutil.move(str(zp), str(INCOMING / "merged" / zp.name))


if __name__ == "__main__":
    main()
