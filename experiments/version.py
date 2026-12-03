"""What every result was produced with, and the check that merged results match.

``record()`` goes into every task's done.json:

  core     hash of the simulator and protocol: ENV_VERSION, observation layout,
           every parameter value (config_hash), shield rules and penalty, and
           the versions of numpy / gymnasium / stable-baselines3
  frozen   sha of each file in frozen/ at the time of the task (SCALE, w*, tuned
           baselines, hyper-parameters, mechanism graph): the inputs it used
  git      commit of the code (informational)

``compatible(rec)`` accepts a result if its core hash equals the local one and
every frozen file it recorded is unchanged locally (files frozen later, which
the task could not have used, do not matter).
"""
from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "frozen"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:12]


def core() -> dict:
    import gymnasium
    import numpy
    import stable_baselines3

    from hydroponics_env import EnvConfig
    from hydroponics_env.env import ENV_VERSION, config_hash
    from hydroponics_env.sensors import OBS_LAYOUT_VERSION
    from .envs import SHIELD_PENALTY, SafetyShield
    d = {"env_version": ENV_VERSION, "obs_layout": OBS_LAYOUT_VERSION, "config": config_hash(EnvConfig()),
         "shield": _sha(inspect.getsource(SafetyShield.rules).encode()), "shield_penalty": SHIELD_PENALTY,
         "numpy": ".".join(numpy.__version__.split(".")[:2]), "gymnasium": gymnasium.__version__,
         "sb3": stable_baselines3.__version__}
    d["hash"] = _sha(json.dumps(d, sort_keys=True).encode())
    return d


def frozen() -> dict:
    return {p.name: _sha(p.read_bytes()) for p in sorted(FROZEN.glob("*.json"))} if FROZEN.exists() else {}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def record() -> dict:
    return {"core": core(), "frozen": frozen(), "git": git_commit()}


def compatible(rec: dict) -> tuple[bool, str]:
    if not rec:
        return False, "no version record"
    here = core()
    if rec.get("core", {}).get("hash") != here["hash"]:
        diff = {k: (rec.get("core", {}).get(k), here[k]) for k in here if rec.get("core", {}).get(k) != here[k]}
        return False, f"simulator/protocol differs: {diff}"
    local = frozen()
    changed = [f for f, h in rec.get("frozen", {}).items() if local.get(f) != h]
    if changed:
        return False, f"frozen inputs changed since the task ran: {changed}"
    return True, "ok"
