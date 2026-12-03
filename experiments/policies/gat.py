"""Graph policy: heterogeneous graph-masked GATv2 (HM-GATv2), for any graph source.

RESEARCH_DESIGN.md §5.3. Twenty nodes (``graph_structure.NODES``) with different
feature widths, from 1 to 6.

1. **Heterogeneous encoders.** Each node projects its own concatenated features with
   its *own* input layer (width -> d). A shared LayerNorm-ReLU-Linear follows, and a
   learned node-identity embedding is added, so even the complete graph knows which
   node is which (MetaMorph, Gupta et al. 2022).
2. **L pre-LayerNorm blocks** (default L = 2):
       h <- h + GATv2-MHA(LN(h); M)
       h <- h + FFN(LN(h))
   GATv2 scoring (Brody et al. 2022) is dynamic, so each receiver can rank its senders
   differently:
       e_ij = a^T LeakyReLU(W_s h_i + W_t h_j + r_ij)
   Messages are  v_ij = W_v h_j + u_ij.
   r_ij and u_ij are learned embeddings of the message direction: self, cause->effect,
   or effect->cause.
   **Hard mask** M = I + A + A^T: attention outside M is impossible (Sferrazza et al. 2024).
   No weight depends on an edge or its type, so **every graph arm has identical
   parameters**; only the mask (``source``) changes.
3. **Readout.** Each actuator's own node vector plus an actuator embedding goes
   through one shared head. With ``source="self"`` (no edges) a mean-pooled context is
   added, the one labelled exception.
4. **Structural guarantee.** An actuator's logits depend only on nodes within L hops
   of it in M (``graph_structure.reach``); this is tested in ``tests/test_experiments.py``.
5. **Critic.** An MLP 128x128 on the raw observation, the same for every learner.
6. **Availability masking** of the logits (``masking.AvailabilityMasking``).

Graph sources: mechanism | causal_sim | causal_data | complete | self. ``rewire=True`` gives a
degree-preserving random rewiring of the source, redrawn from each training seed.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from gymnasium.spaces import MultiBinary, MultiDiscrete
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from . import graph_structure as gs
from .masking import AvailabilityMasking

N_NODES = gs.N_NODES
ACTUATOR_NODES = gs.ACTUATOR_NODES
CRITIC_HIDDEN = (128, 128)
D_MODEL, LAYERS, HEADS = 64, 2, 4


class GATv2Attention(nn.Module):
    """Multi-head GATv2 attention restricted by a fixed mask, with direction embeddings."""

    def __init__(self, d: int, heads: int, allowed: torch.Tensor, direction: torch.Tensor):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.w_s = nn.Linear(d, d, bias=False)
        self.w_t = nn.Linear(d, d, bias=False)
        self.w_v = nn.Linear(d, d, bias=False)
        self.r = nn.Embedding(3, d)                  # direction in the score
        self.u = nn.Embedding(3, d)                  # direction in the message
        self.a = nn.Parameter(torch.randn(heads, self.dh) / np.sqrt(self.dh))
        self.out = nn.Linear(d, d)
        self.register_buffer("neg", torch.where(allowed, 0.0, float("-inf")))
        self.register_buffer("direction", direction)
        self.last_attention = None

    def forward(self, x):                            # x: [B, N, d]
        B, N, _ = x.shape
        H, dh = self.h, self.dh
        s = self.w_s(x).view(B, N, 1, H, dh)         # receiver i
        t = self.w_t(x).view(B, 1, N, H, dh)         # sender j
        r = self.r(self.direction).view(1, N, N, H, dh)
        e = (nn.functional.leaky_relu(s + t + r, 0.2) * self.a).sum(-1)          # [B, N, N, H]
        e = e + self.neg.view(1, N, N, 1)
        alpha = torch.softmax(e, dim=2)                                            # over senders j
        self.last_attention = alpha.detach()
        v = self.w_v(x).view(B, 1, N, H, dh) + self.u(self.direction).view(1, N, N, H, dh)
        m = (alpha.unsqueeze(-1) * v).sum(2).reshape(B, N, H * dh)
        return self.out(m)


class Block(nn.Module):
    def __init__(self, d, heads, allowed, direction):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = GATv2Attention(d, heads, allowed, direction)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

    def forward(self, h):
        h = h + self.att(self.ln1(h))
        return h + self.ffn(self.ln2(h))


class GATExtractor(BaseFeaturesExtractor):
    """obs -> heterogeneous node encoders -> L masked GATv2 blocks -> [B, N*d] node states ++ raw obs."""

    def __init__(self, observation_space, source: str = "mechanism", rewire: bool = False, graph_seed: int = 0,
                 d_model: int = D_MODEL, layers: int = LAYERS, heads: int = HEADS, proposal: bool = True):
        self.obs_dim = int(observation_space.shape[0])
        super().__init__(observation_space, features_dim=N_NODES * d_model + self.obs_dim)
        self.d, self.source, self.layers = d_model, source, layers
        self.n_slots, self.act_idx, self.pooled = N_NODES, list(ACTUATOR_NODES), source == "self"
        # proposal=False (ablation): the actuator nodes do not see the rules' proposed action
        cols = gs.feature_columns(self.obs_dim if proposal else gs.OBS_DIM)
        width = max(len(c) for c in cols)
        idx = torch.full((N_NODES, width), self.obs_dim, dtype=torch.long)      # padding -> a zero column
        for i, c in enumerate(cols):
            idx[i, :len(c)] = torch.tensor(c, dtype=torch.long)
        self.register_buffer("gather", idx)
        self.enc_w = nn.Parameter(torch.randn(N_NODES, width, d_model) / np.sqrt(width))
        self.enc_b = nn.Parameter(torch.zeros(N_NODES, d_model))
        self.enc_out = nn.Sequential(nn.LayerNorm(d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.node_embedding = nn.Parameter(torch.randn(N_NODES, d_model) * 0.1)
        self.edges = gs.edges(source, graph_seed, rewire)
        allowed, direction = gs.mask_and_direction(self.edges)
        allowed_t, dir_t = torch.as_tensor(allowed), torch.as_tensor(direction)
        self.blocks = nn.ModuleList([Block(d_model, heads, allowed_t, dir_t) for _ in range(layers)])
        self.norm = nn.LayerNorm(d_model)

    def encode(self, obs):
        padded = torch.cat([obs, torch.zeros_like(obs[:, :1])], dim=1)
        x = padded[:, self.gather]                                                   # [B, N, F] (padding = 0)
        h = torch.einsum("bnf,nfd->bnd", x, self.enc_w) + self.enc_b
        return self.enc_out(h) + self.node_embedding

    def forward(self, obs):
        h = self.encode(obs)
        for blk in self.blocks:
            h = blk(h)
        return torch.cat([self.norm(h).flatten(1), obs], dim=1)


class SplitLatent(nn.Module):
    """Actor latent = the structured part of the features; critic latent = MLP 128x128 on the raw observation."""

    def __init__(self, actor_dim: int, obs_dim: int, hidden=CRITIC_HIDDEN):
        super().__init__()
        self.actor_dim = actor_dim
        layers, last = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.Tanh()]
            last = h
        self.value_mlp = nn.Sequential(*layers)
        self.latent_dim_pi, self.latent_dim_vf = actor_dim, last

    def forward_actor(self, features):
        return features[:, :self.actor_dim]

    def forward_critic(self, features):
        return self.value_mlp(features[:, self.actor_dim:])

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)


class ActuatorHead(nn.Module):
    """Logits per actuator from [its own slot, actuator embedding] (+ pooled context), one head for all."""

    def __init__(self, d: int, n_slots: int, act_idx, choices: int, pooled: bool = False, hidden: int = 64):
        super().__init__()
        self.d, self.n_slots, self.pooled = d, n_slots, pooled
        self.register_buffer("act_idx", torch.as_tensor(act_idx, dtype=torch.long))
        self.actuator_embedding = nn.Parameter(torch.randn(len(act_idx), 8) * 0.1)
        width = (2 * d if pooled else d) + 8
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.out = nn.Linear(hidden, choices)
        nn.init.orthogonal_(self.out.weight, gain=0.01)
        nn.init.zeros_(self.out.bias)

    def forward(self, latent):
        h = latent.view(latent.shape[0], self.n_slots, self.d)
        act = h[:, self.act_idx]
        parts = [act]
        if self.pooled:
            parts.append(h.mean(1, keepdim=True).expand_as(act))
        parts.append(self.actuator_embedding.unsqueeze(0).expand(h.shape[0], -1, -1))
        return self.out(self.mlp(torch.cat(parts, dim=-1))).flatten(1)

    def follow_bias(self, logit: float):
        """Residual control: start by preferring choice 0 ('follow the rules')."""
        with torch.no_grad():
            self.out.bias[0] += logit


def _choices(action_space) -> int:
    if isinstance(action_space, MultiBinary):
        return 1
    if isinstance(action_space, MultiDiscrete):
        return int(action_space.nvec[0])
    raise ValueError("structured policies need MultiBinary or MultiDiscrete actions")


class StructuredPolicy(AvailabilityMasking, ActorCriticPolicy):
    """Actor = structured extractor + actuator head; critic = MLP on the raw observation."""

    def _build_mlp_extractor(self):
        fx = self.features_extractor
        self.mlp_extractor = SplitLatent(fx.n_slots * fx.d, fx.obs_dim)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        fx = self.features_extractor
        self.action_net = ActuatorHead(fx.d, fx.n_slots, fx.act_idx, _choices(self.action_space),
                                       pooled=getattr(fx, "pooled", False))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class GATPolicy(StructuredPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        kwargs.setdefault("features_extractor_class", GATExtractor)
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)


def actor_parameters(policy) -> int:
    """Parameters on the action path (extractor + head), counting only unmasked weights."""
    fx = policy.features_extractor
    n = sum(p.numel() for name, p in fx.named_parameters() if not name.startswith("masked_"))
    n += getattr(fx, "effective_masked_parameters", 0)
    return int(n + sum(p.numel() for p in policy.action_net.parameters()))
