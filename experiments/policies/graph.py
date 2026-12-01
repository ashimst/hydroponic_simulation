"""Relational causal-graph policy for HydroponicsEnv (PPO).

Nodes are the rig's variables and actuators; edges are the physical
cause -> effect links of the simulator. Design:

1. **Actuator-node readout.** Each actuator's logits come from that actuator's
   own node embedding (plus a pooled context) through a head shared across
   actuators, so the decision has to pass through the graph.
2. **Typed, bidirectional relations.** cause -> effect and effect -> cause are
   separate relations with their own attention, so an actuator hears about the
   variables it drives. Nodes without in-edges of a relation receive nothing.
3. **Trend features** (``experiments.envs.TrendFeatures``) make slow drifts
   (pH, EC, reservoir) visible without a recurrent policy.
4. **Three message-passing rounds** so plant effects reach actuators and back.

``graph`` selects the adjacency: causal | none | full | random (same edge count).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from gymnasium.spaces import MultiBinary, MultiDiscrete
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from hydroponics_env.sensors import OBS_DIM, OBS_NAMES

from ..envs import TREND_ENTRIES

# ---- nodes and the observation entries they own ---------------------------------------
NODES = [
    ("air_temp", ["temperature"]),
    ("humidity", ["humidity"]),
    ("co2", ["co2"]),
    ("light", ["ldr", "dli_24h"]),
    ("ph", ["pH"]),
    ("ec", ["EC"]),
    ("water_temp", ["water_temp"]),
    ("reservoir", ["volume"]),
    ("plant", ["pixel_area", "greenness", "health_index", "tipburn_index", "heat_dose", "camera_staleness"]),
    ("time", ["hour_sin", "hour_cos", "crop_progress"]),
    ("a_ph_up", ["prev_ph_up"]), ("a_ph_down", ["prev_ph_down"]), ("a_ec_up", ["prev_ec_up"]),
    ("a_inlet", ["prev_inlet_fan"]), ("a_exhaust", ["prev_exhaust_fan"]), ("a_light", ["prev_light"]),
    ("a_heater", ["prev_heater"]), ("a_water", ["prev_water_up"]), ("a_cooler", ["prev_cooler"]),
]
NODE_INDEX = {n: i for i, (n, _) in enumerate(NODES)}
N_NODES = len(NODES)
ACTUATOR_NODES = [i for i, (name, _) in enumerate(NODES) if name.startswith("a_")]

# ---- causal edges (cause -> effect), from the simulator's physics ------------------------
_CAUSAL = [
    ("a_heater", "air_temp"), ("a_inlet", "air_temp"), ("a_exhaust", "air_temp"),
    ("a_cooler", "air_temp"), ("a_cooler", "humidity"), ("a_cooler", "co2"),
    ("a_inlet", "humidity"), ("a_exhaust", "humidity"), ("a_inlet", "co2"), ("a_exhaust", "co2"),
    ("a_light", "light"), ("a_light", "air_temp"),
    ("a_ph_up", "ph"), ("a_ph_down", "ph"), ("a_ec_up", "ec"), ("a_ec_up", "ph"),
    ("a_water", "reservoir"), ("a_water", "ec"), ("a_water", "ph"),
    ("time", "light"), ("time", "air_temp"), ("time", "humidity"),
    ("air_temp", "humidity"), ("air_temp", "water_temp"), ("air_temp", "plant"),
    ("humidity", "plant"), ("co2", "plant"), ("light", "plant"), ("light", "air_temp"),
    ("ph", "plant"), ("ec", "plant"), ("water_temp", "plant"),
    ("plant", "reservoir"), ("plant", "humidity"), ("plant", "co2"), ("plant", "ph"), ("plant", "ec"),
    ("reservoir", "ec"), ("reservoir", "ph"), ("reservoir", "plant"),
]
CAUSAL_EDGES = [(NODE_INDEX[s], NODE_INDEX[d]) for s, d in _CAUSAL]


def adjacency(graph: str = "causal", seed: int = 0) -> torch.Tensor:
    """A[dst, src] = 1 if src sends messages to dst (no self-loops)."""
    A = np.zeros((N_NODES, N_NODES), dtype=np.float32)
    if graph == "causal":
        for s, d in CAUSAL_EDGES:
            A[d, s] = 1.0
    elif graph == "full":
        A[:] = 1.0
    elif graph == "random":
        rng = np.random.default_rng(seed)
        off_diag = [(d, s) for d in range(N_NODES) for s in range(N_NODES) if d != s]
        for k in rng.choice(len(off_diag), size=len(CAUSAL_EDGES), replace=False):
            A[off_diag[k]] = 1.0
    elif graph != "none":
        raise ValueError(f"unknown graph {graph!r}")
    np.fill_diagonal(A, 0.0)
    return torch.from_numpy(A)


def _gather_index(with_trends: bool) -> torch.Tensor:
    """[N, F] indices into the zero-padded observation for each node's features."""
    obs_index = {n: i for i, n in enumerate(OBS_NAMES)}
    per_node = []
    for _, feats in NODES:
        cols = [obs_index[f] for f in feats]
        if with_trends:
            cols += [OBS_DIM + TREND_ENTRIES.index(f) for f in feats if f in TREND_ENTRIES]
        per_node.append(cols)
    width = max(len(c) for c in per_node)
    pad = OBS_DIM + (len(TREND_ENTRIES) if with_trends else 0)
    idx = torch.full((N_NODES, width), pad, dtype=torch.long)
    for i, cols in enumerate(per_node):
        idx[i, :len(cols)] = torch.tensor(cols)
    return idx


# ---- relational message passing ------------------------------------------------------------
class RelationalAttention(nn.Module):
    """One relation: masked attention over in-neighbours with relation-specific weights."""

    def __init__(self, d: int, adj: torch.Tensor):
        super().__init__()
        self.lin = nn.Linear(d, d, bias=False)
        self.att_dst = nn.Linear(d, 1, bias=False)
        self.att_src = nn.Linear(d, 1, bias=False)
        self.register_buffer("mask", torch.where(adj > 0, 0.0, -1e9))
        self.register_buffer("has_in", (adj.sum(-1, keepdim=True) > 0).float())

    def forward(self, h):
        m = self.lin(h)
        scores = self.att_dst(m) + self.att_src(m).transpose(1, 2)
        alpha = torch.softmax(nn.functional.leaky_relu(scores, 0.2) + self.mask, dim=-1)
        return (alpha @ m) * self.has_in


class RelationalLayer(nn.Module):
    def __init__(self, d: int, relations: list[torch.Tensor]):
        super().__init__()
        self.rels = nn.ModuleList([RelationalAttention(d, a) for a in relations])
        self.self_lin = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)

    def forward(self, h):
        msg = self.self_lin(h) + sum(rel(h) for rel in self.rels)
        h = self.norm1(h + torch.relu(msg))
        return self.norm2(h + self.ff(h))


class RelationalGraphExtractor(BaseFeaturesExtractor):
    """obs (optionally with trends) -> node features -> typed message passing -> [B, N*d]."""

    def __init__(self, observation_space, graph: str = "causal", d_model: int = 32,
                 n_layers: int = 3, bidirectional: bool = True, graph_seed: int = 0):
        super().__init__(observation_space, features_dim=N_NODES * d_model)
        with_trends = observation_space.shape[0] > OBS_DIM
        self.register_buffer("gather", _gather_index(with_trends))
        self.inp = nn.Linear(self.gather.shape[1], d_model)
        self.node_embedding = nn.Parameter(torch.randn(N_NODES, d_model) * 0.1)
        A = adjacency(graph, graph_seed)
        relations = [A, A.T.contiguous()] if bidirectional else [A]
        self.layers = nn.ModuleList([RelationalLayer(d_model, relations) for _ in range(n_layers)])
        self.d_model = d_model

    def forward(self, obs):
        padded = torch.cat([obs, torch.zeros_like(obs[:, :1])], dim=1)
        h = self.inp(padded[:, self.gather]) + self.node_embedding
        for layer in self.layers:
            h = layer(h)
        return h.flatten(1)


# ---- actuator-node policy head ----------------------------------------------------------------
class ActuatorHead(nn.Module):
    """Per-actuator logits from each actuator node + pooled context; one head for all actuators."""

    def __init__(self, d: int, choices: int, hidden: int = 64):
        super().__init__()
        self.d, self.choices = d, choices
        self.register_buffer("act_idx", torch.tensor(ACTUATOR_NODES))
        self.actuator_embedding = nn.Parameter(torch.randn(len(ACTUATOR_NODES), 8) * 0.1)
        self.mlp = nn.Sequential(nn.Linear(2 * d + 8, hidden), nn.ReLU())
        self.out = nn.Linear(hidden, choices)
        nn.init.orthogonal_(self.out.weight, gain=0.01)
        nn.init.zeros_(self.out.bias)

    def forward(self, latent):
        h = latent.view(latent.shape[0], -1, self.d)
        act = h[:, self.act_idx]
        ctx = h.mean(dim=1, keepdim=True).expand_as(act)
        emb = self.actuator_embedding.unsqueeze(0).expand(h.shape[0], -1, -1)
        return self.out(self.mlp(torch.cat([act, ctx, emb], dim=-1))).flatten(1)

    def follow_bias(self, logit: float):
        """Residual control: start by preferring choice 0 ('follow the rules')."""
        with torch.no_grad():
            self.out.bias[0] += logit


class ActuatorGraphPolicy(ActorCriticPolicy):
    """Actor reads actions off actuator nodes; critic is an MLP over all node embeddings."""

    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        kwargs.setdefault("net_arch", dict(pi=[], vf=[128, 128]))
        kwargs.setdefault("features_extractor_class", RelationalGraphExtractor)
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        if isinstance(self.action_space, MultiBinary):
            choices = 1
        elif isinstance(self.action_space, MultiDiscrete):
            choices = int(self.action_space.nvec[0])
        else:
            raise ValueError("ActuatorGraphPolicy needs MultiBinary or MultiDiscrete actions")
        self.action_net = ActuatorHead(self.features_extractor.d_model, choices)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
