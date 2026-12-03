"""Masked MLP (``mmlp_*``): the graph prior without attention or message passing.

RESEARCH_DESIGN.md §5.3, after MADE (Germain et al. 2015) and StrNN (Chen et al. 2023).

1. The observation is concatenated as it is (47 entries for the residual learners).
2. The hidden units are split into one group per actuator. Group a is connected only to
   the input columns of the nodes within L hops of a in M = I + A + A^T, the same reach
   as HM-GATv2 with L layers (``graph_structure.reach``). Layer 2 is block-diagonal,
   so groups never mix.
3. Each group's output goes through the same shared actuator head as HM-GATv2.

So actuator a's logits depend on exactly the inputs HM-GATv2's could depend on. The only
difference is attention and message passing.

The group width is chosen so the **effective** actor parameter count (unmasked weights,
biases and head) is closest to HM-GATv2's at the same graph source.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from hydroponics_env.sensors import N_ACT

from . import graph_structure as gs
from .gat import LAYERS, GATExtractor, StructuredPolicy


def input_mask(source: str, obs_dim: int, layers: int = LAYERS, seed: int = 0, rewire: bool = False) -> np.ndarray:
    """[obs_dim, N_ACT]: column c may reach actuator k."""
    cols = gs.feature_columns(obs_dim)
    R = gs.reach(gs.edges(source, seed, rewire), layers)
    M = np.zeros((obs_dim, N_ACT), dtype=bool)
    for k, node in enumerate(gs.ACTUATOR_NODES):
        for j in np.flatnonzero(R[node]):
            M[cols[j], k] = True
    return M


def _head_params(g, choices=3, hidden=64):
    return (g + 8) * hidden + hidden + hidden * hidden + hidden + hidden * choices + choices + N_ACT * 8


def effective_parameters(M_in: np.ndarray, g: int, choices: int = 3) -> int:
    return int(M_in.sum() * g + N_ACT * g + N_ACT * g * g + N_ACT * g + _head_params(g, choices))


def matched_width(M_in: np.ndarray, target: int, choices: int = 3) -> int:
    return min(range(4, 513), key=lambda g: abs(effective_parameters(M_in, g, choices) - target))


def gat_actor_parameters(observation_space, choices: int = 3) -> int:
    fx = GATExtractor(observation_space, source="complete")
    return int(sum(p.numel() for p in fx.parameters()) + _head_params(fx.d, choices))


class MaskedMLPExtractor(BaseFeaturesExtractor):
    """obs -> per-actuator masked hidden groups [B, N_ACT, g] ++ raw obs."""

    def __init__(self, observation_space, source: str = "mechanism", rewire: bool = False, graph_seed: int = 0,
                 layers: int = LAYERS, group_width: int | None = None, choices: int = 3):
        obs_dim = int(observation_space.shape[0])
        M_in = input_mask(source, obs_dim, layers, graph_seed, rewire)
        g = group_width or matched_width(M_in, gat_actor_parameters(observation_space, choices), choices)
        super().__init__(observation_space, features_dim=N_ACT * g + obs_dim)
        self.obs_dim, self.d, self.source = obs_dim, g, source
        self.n_slots, self.act_idx, self.pooled = N_ACT, list(range(N_ACT)), False
        m1 = np.repeat(M_in, g, axis=1).astype(np.float32)                      # [obs, N_ACT*g]
        m2 = np.kron(np.eye(N_ACT), np.ones((g, g))).astype(np.float32)          # block diagonal
        self.register_buffer("mask1", torch.as_tensor(m1))
        self.register_buffer("mask2", torch.as_tensor(m2))
        fan_in = np.maximum(M_in.sum(0), 1).repeat(g)
        self.masked_w1 = nn.Parameter(torch.randn(obs_dim, N_ACT * g) / torch.as_tensor(np.sqrt(fan_in),
                                                                                          dtype=torch.float32))
        self.b1 = nn.Parameter(torch.zeros(N_ACT * g))
        self.masked_w2 = nn.Parameter(torch.randn(N_ACT * g, N_ACT * g) / np.sqrt(g))
        self.b2 = nn.Parameter(torch.zeros(N_ACT * g))
        self.effective_masked_parameters = int(m1.sum() + m2.sum())

    def forward(self, obs):
        h = torch.relu(obs @ (self.masked_w1 * self.mask1) + self.b1)
        h = torch.relu(h @ (self.masked_w2 * self.mask2) + self.b2)
        return torch.cat([h, obs], dim=1)


class MaskedMLPPolicy(StructuredPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        kwargs.setdefault("features_extractor_class", MaskedMLPExtractor)
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)
