"""Mechanism-informed graph (MIG) policy.

Built from what the interpretability of the first graph policy showed: with one
input projection shared by every node, the 10-feature plant/camera node dominated
every actuator's decision (≈55 % of the saliency, even for pH and fans), attention
stayed near-uniform, and actor and critic shared one graph encoder. MIG changes
each of those:

1. **Per-node encoders.** Every node encodes its own sensors with its own weights,
   so a wide node cannot drown out a narrow one.
2. **Typed mechanism messages, degree-normalised.** Edges are typed by mechanism
   (actuation, exogenous forcing, physics, crop response, crop feedback), each type
   has its own message map, messages are averaged over in-neighbours, and a gated
   (GRU) update keeps each node's own state. No softmax attention: it learned
   near-uniform weights anyway.
3. **Topology is the experiment.**
   * ``dag``    – the causal graph with crop-feedback edges removed (acyclic). One
                  forward sweep in topological order (forcings → actuators → climate
                  / root zone → plant), then one backward sweep against the arrows
                  (plant → states → actuators): each actuator hears exactly about the
                  variables it can change, after they know their own causes.
   * ``cyclic`` – the full causal graph *with* feedback loops (plant ↔ climate /
                  reservoir), K synchronous rounds over both directions.
   * controls   – ``random`` (same number of edges), ``full`` (complete graph, no
                  prior), ``none`` (no messages).
4. **Mechanism readout.** Each actuator's logits come from its own node plus the
   plant node (the objective) through one head shared by all actuators.
5. **Decoupled critic.** The value function is an MLP on the raw observation, so
   value-regression gradients never shape the policy's graph (``critic="shared"``
   restores the old coupling as an ablation).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from gymnasium.spaces import MultiBinary, MultiDiscrete
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from hydroponics_env.sensors import OBS_DIM, OBS_NAMES

from .graph import _CAUSAL, ACTUATOR_NODES, N_NODES, NODE_INDEX, NODES

KIND = {n: ("actuator" if n.startswith("a_") else "exogenous" if n == "time" else
            "plant" if n == "plant" else "state") for n, _ in NODES}
FEEDBACK = [(s, d) for s, d in _CAUSAL if KIND[s] == "plant"]          # the edges that close loops
DAG_EDGES = [(s, d) for s, d in _CAUSAL if (s, d) not in FEEDBACK]
EDGE_TYPES = ("actuation", "exogenous", "physics", "crop_response", "crop_feedback")
PLANT = NODE_INDEX["plant"]


def edge_type(s: str, d: str) -> str:
    ks, kd = KIND[s], KIND[d]
    if ks == "actuator":
        return "actuation"
    if ks == "exogenous":
        return "exogenous"
    if ks == "plant":
        return "crop_feedback"
    return "crop_response" if kd == "plant" else "physics"


def edges(topology: str, seed: int = 0) -> list[tuple[str, str]]:
    names = [n for n, _ in NODES]
    if topology == "dag":
        return list(DAG_EDGES)
    if topology == "cyclic":
        return list(_CAUSAL)
    if topology == "none":
        return []
    if topology == "full":
        return [(s, d) for s in names for d in names if s != d]
    if topology == "random":
        rng = np.random.default_rng(seed)
        pairs = [(s, d) for s in names for d in names if s != d]
        return [pairs[k] for k in rng.choice(len(pairs), size=len(_CAUSAL), replace=False)]
    raise ValueError(f"unknown topology {topology!r}")


def topological_levels(edge_list) -> list[list[int]]:
    """Longest-path levels of a DAG; raises if the edge list has a cycle."""
    parents = {i: set() for i in range(N_NODES)}
    for s, d in edge_list:
        parents[NODE_INDEX[d]].add(NODE_INDEX[s])
    level, remaining = {}, set(range(N_NODES))
    while remaining:
        ready = [i for i in remaining if all(p in level for p in parents[i])]
        if not ready:
            raise ValueError("graph has a cycle")
        for i in ready:
            level[i] = 1 + max((level[p] for p in parents[i]), default=-1)
            remaining.discard(i)
    return [[i for i in range(N_NODES) if level[i] == k] for k in range(max(level.values()) + 1)]


def _relations(edge_list, typed=True):
    """[R, N, N] row-normalised adjacencies (dst, src): each type forward and reversed."""
    types = EDGE_TYPES if typed else ("any",)
    mats = []
    for direction in ("fwd", "bwd"):
        for t in types:
            A = np.zeros((N_NODES, N_NODES), dtype=np.float32)
            for s, d in edge_list:
                if typed and edge_type(s, d) != t:
                    continue
                i, j = NODE_INDEX[d], NODE_INDEX[s]
                if direction == "fwd":
                    A[i, j] = 1.0
                else:
                    A[j, i] = 1.0
            deg = A.sum(1, keepdims=True)
            mats.append(np.where(deg > 0, A / np.maximum(deg, 1.0), 0.0))
    return torch.tensor(np.array(mats))


class MIGExtractor(BaseFeaturesExtractor):
    """obs -> per-node encoders -> typed message passing -> [B, N*d] node states ++ raw obs."""

    def __init__(self, observation_space, topology: str = "dag", d_model: int = 48, rounds: int = 3,
                 typed: bool = True, graph_seed: int = 0):
        self.obs_dim = int(observation_space.shape[0])
        super().__init__(observation_space, features_dim=N_NODES * d_model + self.obs_dim)
        self.d, self.topology, self.rounds = d_model, topology, rounds
        obs_index = {n: i for i, n in enumerate(OBS_NAMES)}
        cols = [[obs_index[f] for f in feats] for _, feats in NODES]
        width = max(len(c) for c in cols)
        idx = torch.full((N_NODES, width), self.obs_dim, dtype=torch.long)      # pad -> zero column
        mask = torch.zeros(N_NODES, width)
        for i, c in enumerate(cols):
            idx[i, :len(c)] = torch.tensor(c)
            mask[i, :len(c)] = 1.0
        self.register_buffer("gather", idx)
        self.register_buffer("feat_mask", mask)
        # per-node encoders (own weights per node)
        self.enc_w = nn.Parameter(torch.randn(N_NODES, width, d_model) / np.sqrt(width))
        self.enc_b = nn.Parameter(torch.zeros(N_NODES, d_model))
        self.enc_out = nn.Sequential(nn.LayerNorm(d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.node_embedding = nn.Parameter(torch.randn(N_NODES, d_model) * 0.1)
        E = edges(topology, graph_seed)
        rel = _relations(E, typed=typed)
        self.register_buffer("rel", rel)                                   # [R, N, N]
        self.msg = nn.Parameter(torch.randn(rel.shape[0], d_model, d_model) / np.sqrt(d_model))
        self.gru = nn.GRUCell(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        half = rel.shape[0] // 2
        if topology == "dag":
            levels = topological_levels(E)
            sweeps = [(lv, slice(0, half)) for lv in levels] + [(lv, slice(half, None)) for lv in levels[::-1]]
        else:
            sweeps = [(list(range(N_NODES)), slice(None))] * (rounds if E else 0)
        # Each sweep updates only its own nodes (a DAG level, or every node for synchronous rounds):
        # messages are computed for those rows only, then written back (same result as masking).
        self.sweeps = []
        for k, (nodes, rel_slice) in enumerate(sweeps):
            idx = torch.tensor(sorted(nodes), dtype=torch.long)
            sub = rel[rel_slice][:, idx, :]                                   # [R, n, N]
            self.register_buffer(f"sweep_idx_{k}", idx)
            self.register_buffer(f"sweep_rel_{k}", sub.permute(1, 0, 2).reshape(len(idx), -1).contiguous())
            self.sweeps.append((k, rel_slice, len(idx) == N_NODES))

    def encode(self, obs):
        padded = torch.cat([obs, torch.zeros_like(obs[:, :1])], dim=1)
        x = padded[:, self.gather] * self.feat_mask                         # [B, N, F]
        h = torch.einsum("bnf,nfd->bnd", x, self.enc_w) + self.enc_b
        return self.enc_out(h) + self.node_embedding

    def propagate(self, h):
        B, d = h.shape[0], self.d
        for k, rs, full in self.sweeps:
            idx, rel = getattr(self, f"sweep_idx_{k}"), getattr(self, f"sweep_rel_{k}")   # [n], [n, R*N]
            W = self.msg[rs]                                                  # [R, d, d]
            R = W.shape[0]
            # sum_r rel_r @ (h @ W_r), as two plain matmuls
            hw = (h @ W.permute(1, 0, 2).reshape(d, R * d)).view(B, N_NODES, R, d)
            m = rel @ hw.permute(0, 2, 1, 3).reshape(B, R * N_NODES, d)       # [B, n, d]
            n = idx.shape[0]
            h_old = h if full else h[:, idx]
            upd = self.gru(self.norm(m).reshape(-1, d), h_old.reshape(-1, d)).view(B, n, d)
            h = upd if full else h.index_copy(1, idx, upd)
        return h

    def forward(self, obs):
        h = self.propagate(self.encode(obs))
        return torch.cat([h.flatten(1), obs], dim=1)


class SplitLatent(nn.Module):
    """Actor latent = graph node states; critic latent = MLP on raw obs (or on the graph if shared)."""

    def __init__(self, graph_dim: int, obs_dim: int, critic: str = "separate", hidden=(256, 256)):
        super().__init__()
        self.graph_dim, self.critic = graph_dim, critic
        src = obs_dim if critic == "separate" else graph_dim
        layers, last = [], src
        for h in hidden:
            layers += [nn.Linear(last, h), nn.Tanh()]
            last = h
        self.value_mlp = nn.Sequential(*layers)
        self.latent_dim_pi, self.latent_dim_vf = graph_dim, last

    def forward_actor(self, features):
        return features[:, :self.graph_dim]

    def forward_critic(self, features):
        x = features[:, self.graph_dim:] if self.critic == "separate" else features[:, :self.graph_dim]
        return self.value_mlp(x)

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)


class MechanismHead(nn.Module):
    """Logits for each actuator from [own node, plant node, actuator id]; shared across actuators."""

    def __init__(self, d: int, choices: int, hidden: int = 64):
        super().__init__()
        self.d, self.choices = d, choices
        self.register_buffer("act_idx", torch.tensor(ACTUATOR_NODES))
        self.actuator_embedding = nn.Parameter(torch.randn(len(ACTUATOR_NODES), 8) * 0.1)
        self.mlp = nn.Sequential(nn.Linear(2 * d + 8, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.out = nn.Linear(hidden, choices)
        nn.init.orthogonal_(self.out.weight, gain=0.01)
        nn.init.zeros_(self.out.bias)

    def forward(self, latent):
        h = latent.view(latent.shape[0], N_NODES, self.d)
        act = h[:, self.act_idx]
        plant = h[:, PLANT:PLANT + 1].expand_as(act)
        emb = self.actuator_embedding.unsqueeze(0).expand(h.shape[0], -1, -1)
        return self.out(self.mlp(torch.cat([act, plant, emb], dim=-1))).flatten(1)

    def follow_bias(self, logit: float):
        with torch.no_grad():
            self.out.bias[0] += logit


class MIGPolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, critic: str = "separate", **kwargs):
        self.critic_mode = critic
        kwargs.setdefault("features_extractor_class", MIGExtractor)
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build_mlp_extractor(self):
        fx = self.features_extractor
        self.mlp_extractor = SplitLatent(N_NODES * fx.d, fx.obs_dim, critic=self.critic_mode)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        if isinstance(self.action_space, MultiBinary):
            choices = 1
        elif isinstance(self.action_space, MultiDiscrete):
            choices = int(self.action_space.nvec[0])
        else:
            raise ValueError("MIGPolicy needs MultiBinary or MultiDiscrete actions")
        self.action_net = MechanismHead(self.features_extractor.d, choices)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
