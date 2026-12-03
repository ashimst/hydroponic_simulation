"""Merge result zips from Kaggle (or any helper) into results/.

    1. Put every downloaded hydro_*.zip in outsourcing/incoming/
    2. python outsourcing/merge_results.py            (add --force to overwrite existing results)

Each task folder in a zip (a folder with a done.json) is checked before it is added:
its version record must match this checkout (same simulator and protocol, and the
frozen inputs it used unchanged; ``experiments/version.py``). Mismatched tasks are
rejected and listed, so a result produced with different physics or a different w*
can never enter the study. A task already present locally is skipped (unless --force),
so merging the same zip twice, or two people running the same part, is harmless.
Merged zips are moved to outsourcing/incoming/merged/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INCOMING = REPO / "outsourcing" / "incoming"
sys.path.insert(0, str(REPO))


def merge(zip_path: Path, force=False) -> dict:
    from experiments.version import compatible
    counts = {"added": 0, "skipped": 0, "rejected": 0}
    with zipfile.ZipFile(zip_path) as z:
        manifest = json.loads(z.read("manifest.json"))
        names = z.namelist()
        print(f"{zip_path.name}: batch {manifest['batch']} part {manifest['part']} "
              f"(commit {manifest['git_commit'][:8]}, host {manifest['host']})")
        task_dirs = sorted({n.rsplit("/", 1)[0] for n in names if n.startswith("results/") and n.endswith("/done.json")})
        for d in task_dirs:
            rec = json.loads(z.read(d + "/done.json"))
            if rec.get("smoke"):
                print(f"  skip  {d} (smoke run)")
                counts["skipped"] += 1
                continue
            ok, why = compatible(rec.get("version", {}))
            if not ok:
                print(f"  REJECT {d}: {why}")
                counts["rejected"] += 1
                continue
            dest = REPO / d
            if (dest / "done.json").exists() and not force:
                print(f"  skip  {d} (already here)")
                counts["skipped"] += 1
                continue
            if dest.exists():
                shutil.rmtree(dest)
            for n in names:
                if n.startswith(d + "/"):
                    z.extract(n, REPO)
            print(f"  added {d}")
            counts["added"] += 1
        for n in names:
            if n.startswith("results/logs/"):
                z.extract(n, REPO)
        for t in manifest["tasks"]:
            if t["status"] != "done":
                print(f"  note: {t['id']} was '{t['status']}' -> rerun that task")
    return counts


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
        c = merge(zp, a.force)
        print(f"  -> {c['added']} added, {c['skipped']} skipped, {c['rejected']} rejected")
        shutil.move(str(zp), str(INCOMING / "merged" / zp.name))


if __name__ == "__main__":
    main()
