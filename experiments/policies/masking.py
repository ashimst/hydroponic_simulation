"""Action masking for unavailable actuators (Huang & Ontañón 2022), shared by every learner.

The environment already forces an unavailable actuator off. The mask also removes its other
choices from the policy distribution, so the policy gradient and the entropy bonus are not
spent on actions that cannot happen:

  * residual learners (MultiDiscrete, 3 choices per actuator: follow / off / on): only "off" remains;
  * pure learners (MultiBinary, one Bernoulli logit per actuator): the logit is pushed to "off".

The availability bits are read from the observation (``avail_<actuator>``, +1 available, -1 not).
Masked logits are set to a large negative number (not -inf), so entropies stay finite.
"""
from __future__ import annotations

import torch
from stable_baselines3.common.distributions import BernoulliDistribution, MultiCategoricalDistribution
from stable_baselines3.common.policies import ActorCriticPolicy

from hydroponics_env.sensors import N_ACT

from . import graph_structure as gs

MASKED_LOGIT = -1e8
OFF = 1                                         # residual choice "force off"


class AvailabilityMasking:
    """Mixin for an SB3 ``ActorCriticPolicy``; put it first in the bases."""

    def _set_mask(self, obs):
        obs = obs if isinstance(obs, torch.Tensor) else torch.as_tensor(obs)
        cols = torch.as_tensor(gs.availability_columns(), device=obs.device)
        self._unavailable = obs.index_select(1, cols) < 0.0          # [B, N_ACT]

    # SB3 reaches the action distribution through these three entry points
    def forward(self, obs, deterministic=False):
        self._set_mask(obs)
        return super().forward(obs, deterministic)

    def evaluate_actions(self, obs, actions):
        self._set_mask(obs)
        return super().evaluate_actions(obs, actions)

    def get_distribution(self, obs):
        self._set_mask(obs)
        return super().get_distribution(obs)

    def _get_action_dist_from_latent(self, latent_pi):
        logits = self.action_net(latent_pi)
        un = getattr(self, "_unavailable", None)
        if un is not None and un.shape[0] == logits.shape[0] and bool(un.any()):
            if isinstance(self.action_dist, MultiCategoricalDistribution):
                k = logits.shape[1] // N_ACT
                lg = logits.view(-1, N_ACT, k)
                keep = torch.zeros(k, dtype=torch.bool, device=logits.device)
                keep[OFF] = True
                drop = un.unsqueeze(-1) & ~keep
                logits = lg.masked_fill(drop, MASKED_LOGIT).view_as(logits)
            elif isinstance(self.action_dist, BernoulliDistribution):
                logits = logits.masked_fill(un, MASKED_LOGIT)
        return self.action_dist.proba_distribution(action_logits=logits)


class MaskedMlpPolicy(AvailabilityMasking, ActorCriticPolicy):
    """SB3's MLP actor-critic with availability masking (the MLP learners)."""
