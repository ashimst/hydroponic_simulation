"""Graph structure for the graph policies: the twenty nodes, the graph sources, masks and reach.

Twenty nodes, one per observable variable group, exogenous driver or actuator.
Each node owns a fixed set of observation entries, so nodes have different
feature widths: from 1 (EC) to 6 (plant).

Graph sources (RESEARCH_DESIGN.md §6), all frozen in ``frozen/graphs/<source>.json``:

  mechanism    the mechanism-informed graph (MIG): handcrafted from domain knowledge,
               mapped mechanically onto these nodes (``derive_mechanism``)
  causal_sim   the simulator causal graph: direct effects over 1 step / 1 h / 24 h,
               bootstrap-stable (``derive_causal_sim``)
  causal_data  the data-derived causal graph: PCMCI+ on simulated rig logs with dither
               (``derive_causal_data``)

(derivations in ``experiments.graph_sources``)

Controls, built here rather than frozen:

  complete  every pair of nodes; full attention
  self      no edges (each node sees only itself)

``rewire=True`` returns a degree-preserving random rewiring of a source, with
every node's in- and out-degree unchanged (Maslov & Sneppen 2002). It is drawn
from the training seed, so every seed gets a new random graph.

Edges are directed cause -> effect. The policy's attention mask is
M = I + A + A^T: messages flow both ways, and the direction is kept as a
learned embedding (``mask_and_direction``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hydroponics_env.sensors import ACTUATOR_NAMES, N_ACT, OBS_DIM, OBS_NAMES

ROOT = Path(__file__).resolve().parents[2]
GRAPHS = ROOT / "frozen" / "graphs"
CACHE = ROOT / "results" / "cache" / "graphs"

STATE_NODES = [
    ("air_temp", ["temperature"]),
    ("humidity", ["humidity"]),
    ("co2", ["co2"]),
    ("light", ["ldr", "dli_24h"]),
    ("ph", ["pH"]),
    ("ec", ["EC"]),
    ("water_temp", ["water_temp"]),
    ("reservoir", ["volume"]),
    ("plant", ["pixel_area", "greenness", "health_index", "tipburn_index", "heat_dose", "camera_staleness"]),
]
EXOGENOUS_NODES = [
    ("weather", ["outdoor_temperature", "outdoor_humidity"]),
    ("time", ["hour_sin", "hour_cos", "crop_progress"]),
]
ACT_NODE = {a: f"a_{a}" for a in ACTUATOR_NAMES}
ACTUATOR_NODE_LIST = [(ACT_NODE[a], [f"prev_{a}", f"avail_{a}", f"proposed_{a}"]) for a in ACTUATOR_NAMES]
NODES = STATE_NODES + EXOGENOUS_NODES + ACTUATOR_NODE_LIST
NODE_NAMES = [n for n, _ in NODES]
NODE_INDEX = {n: i for i, n in enumerate(NODE_NAMES)}
N_NODES = len(NODES)
ACTUATOR_NODES = [NODE_INDEX[ACT_NODE[a]] for a in ACTUATOR_NAMES]
TARGET_NODES = [n for n, _ in STATE_NODES]                     # nodes with causes (sources of a derived graph)
KIND = {**{n: "state" for n, _ in STATE_NODES}, "plant": "plant", "weather": "exogenous", "time": "exogenous",
        **{ACT_NODE[a]: "actuator" for a in ACTUATOR_NAMES}}
EDGE_TYPES = ("actuation", "exogenous", "physics", "crop_response", "crop_feedback")
# The clock drives the sun and the outdoor weather: knowledge edges (time has no physical state).
KNOWLEDGE_EDGES = [("time", "light"), ("time", "weather")]
SOURCES = ("mechanism", "causal_sim", "causal_data")
CONTROLS = ("complete", "self")
# Direction codes for the attention mask
SELF, CAUSE_TO_EFFECT, EFFECT_TO_CAUSE = 0, 1, 2


def feature_columns(obs_dim: int) -> list[list[int]]:
    """Observation columns owned by each node; the residual's proposed action sits after OBS_DIM."""
    idx = {n: i for i, n in enumerate(OBS_NAMES)}
    for k, a in enumerate(ACTUATOR_NAMES):
        idx[f"proposed_{a}"] = OBS_DIM + k if obs_dim >= OBS_DIM + N_ACT else None
    return [[idx[f] for f in feats if idx.get(f) is not None] for _, feats in NODES]


def availability_columns() -> list[int]:
    idx = {n: i for i, n in enumerate(OBS_NAMES)}
    return [idx[f"avail_{a}"] for a in ACTUATOR_NAMES]


def edge_type(s: str, d: str) -> str:
    ks, kd = KIND[s], KIND[d]
    if ks == "actuator":
        return "actuation"
    if ks == "exogenous":
        return "exogenous"
    if ks == "plant":
        return "crop_feedback"
    return "crop_response" if kd == "plant" else "physics"


def make_edge(s: str, d: str, **extra) -> dict:
    return {"src": s, "dst": d, "type": edge_type(s, d), **extra}


def validate(edge_list: list[dict]):
    """Every edge joins known nodes, nothing points into an actuator, and only time points into weather."""
    for e in edge_list:
        s, d = e["src"], e["dst"]
        if s not in NODE_INDEX or d not in NODE_INDEX or s == d:
            raise ValueError(f"bad edge {s} -> {d}")
        if KIND[d] == "actuator":
            raise ValueError(f"edge into an actuator: {s} -> {d}")
        if KIND[d] == "exogenous" and (s, d) not in KNOWLEDGE_EDGES:
            raise ValueError(f"edge into an exogenous node: {s} -> {d}")
    pairs = [(e["src"], e["dst"]) for e in edge_list]
    if len(pairs) != len(set(pairs)):
        raise ValueError("duplicate edges")


# ---------------------------------------------------------------- sources
def load(source: str) -> dict:
    """The frozen graph of ``source`` (falling back to the derivation cache before the freeze)."""
    for path in (GRAPHS / f"{source}.json", CACHE / f"{source}.json"):
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"graph {source!r} not derived yet: run `python -m experiments graphs {source}`")


def edges(source: str, seed: int = 0, rewire: bool = False) -> list[dict]:
    if source == "complete":
        return [make_edge(s, d) for s in NODE_NAMES for d in NODE_NAMES if s != d]
    if source == "self":
        return []
    if source not in SOURCES:
        raise ValueError(f"unknown graph source {source!r}")
    E = [dict(e) for e in load(source)["edges"]]
    return rewired(E, seed) if rewire else E


def rewired(edge_list: list[dict], seed: int, swaps_per_edge: int = 20) -> list[dict]:
    """Degree-preserving random rewiring (directed double-edge swaps: a->b, c->d  =>  a->d, c->b).

    In- and out-degree of every node are kept; no self-loops, duplicates, edges into an
    actuator, or edges into an exogenous node are created.
    """
    rng = np.random.default_rng(seed)
    pairs = [(e["src"], e["dst"]) for e in edge_list]
    present = set(pairs)

    def allowed(s, d):
        return s != d and (s, d) not in present and KIND[d] != "actuator" and \
            (KIND[d] != "exogenous" or (s, d) in KNOWLEDGE_EDGES)

    n = len(pairs)
    for _ in range(swaps_per_edge * n):
        i, j = rng.integers(n, size=2)
        if i == j:
            continue
        (a, b), (c, d) = pairs[i], pairs[j]
        if allowed(a, d) and allowed(c, b) and a != c and b != d:
            present -= {(a, b), (c, d)}
            present |= {(a, d), (c, b)}
            pairs[i], pairs[j] = (a, d), (c, b)
    return [make_edge(s, d, rewired=True) for s, d in pairs]


# ---------------------------------------------------------------- matrices
def adjacency(edge_list: list[dict]) -> np.ndarray:
    """A[src, dst] = 1 for each edge src -> dst."""
    A = np.zeros((N_NODES, N_NODES), dtype=np.int8)
    for e in edge_list:
        A[NODE_INDEX[e["src"]], NODE_INDEX[e["dst"]]] = 1
    return A


def mask_and_direction(edge_list: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """For receiver i and sender j: allowed[i, j] (M = I + A + A^T) and the direction code of the message.

    The code is SELF on the diagonal, CAUSE_TO_EFFECT if j -> i is an edge (i hears its cause),
    else EFFECT_TO_CAUSE (i hears a variable it drives).
    """
    A = adjacency(edge_list)
    hears_cause = A.T.astype(bool)                       # [i, j]: edge j -> i
    hears_effect = A.astype(bool)                        # [i, j]: edge i -> j
    allowed = hears_cause | hears_effect | np.eye(N_NODES, dtype=bool)
    code = np.where(hears_cause, CAUSE_TO_EFFECT, EFFECT_TO_CAUSE)
    np.fill_diagonal(code, SELF)
    return allowed, np.where(allowed, code, SELF).astype(np.int64)


def reach(edge_list: list[dict], layers: int) -> np.ndarray:
    """reach[i, j]: node j can influence node i's state after ``layers`` masked attention layers."""
    allowed, _ = mask_and_direction(edge_list)
    M = allowed.astype(np.int64)                         # M[i, j]: i receives from j (M includes I)
    P = np.eye(N_NODES, dtype=np.int64)
    for _ in range(layers):
        P = ((P @ M) > 0).astype(np.int64)
    return P.astype(bool)


def actuator_reach(edge_list: list[dict], layers: int) -> dict:
    """For each actuator: the nodes its logits can depend on after ``layers`` layers."""
    R = reach(edge_list, layers)
    return {a: [NODE_NAMES[j] for j in np.flatnonzero(R[NODE_INDEX[ACT_NODE[a]]])] for a in ACTUATOR_NAMES}


def mechanism_sets(source: str = "causal_sim") -> dict:
    """For each actuator: the observation entries it acts on directly (for mechanism specificity)."""
    cols = dict(NODES)
    out = {}
    E = edges(source)
    for a in ACTUATOR_NAMES:
        node = ACT_NODE[a]
        direct = sorted({e["dst"] for e in E if e["src"] == node})
        out[a] = [f for n in direct for f in cols[n]] + [f"prev_{a}"]
    return out


def structural_distance(E1: list[dict], E2: list[dict]) -> dict:
    """Structural Hamming distance (directed edge additions + deletions), precision and recall of E1 vs E2."""
    a = {(e["src"], e["dst"]) for e in E1}
    b = {(e["src"], e["dst"]) for e in E2}
    tp = len(a & b)
    return {"shd": len(a ^ b), "precision": tp / len(a) if a else float("nan"),
            "recall": tp / len(b) if b else float("nan"), "n_edges": (len(a), len(b)), "common": tp}
