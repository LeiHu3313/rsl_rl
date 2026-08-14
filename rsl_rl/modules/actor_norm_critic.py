# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.

"""Actor-critic variant used by the UniTracker GR3 teacher."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules.actor_critic import ActorCritic
from rsl_rl.utils import resolve_nn_activation


class ActorNormCritic(ActorCritic):
    """``ActorCritic`` with LayerNorm before the actor output projection.

    The extra normalization is the only architectural difference from the
    upstream v3.1.2 actor.  The RNG state is restored after the base
    constructor so initialization remains compatible with the original local
    UniTracker RSL-RL extension.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        actor_hidden_dims: tuple[int] | list[int] = [256, 256, 256],
        critic_hidden_dims: tuple[int] | list[int] = [256, 256, 256],
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        state_dependent_std: bool = False,
        **kwargs: dict[str, Any],
    ) -> None:
        rng_state = torch.get_rng_state()
        super().__init__(
            obs=obs,
            obs_groups=obs_groups,
            num_actions=num_actions,
            actor_obs_normalization=actor_obs_normalization,
            critic_obs_normalization=critic_obs_normalization,
            actor_hidden_dims=actor_hidden_dims,
            critic_hidden_dims=critic_hidden_dims,
            activation=activation,
            init_noise_std=init_noise_std,
            noise_std_type=noise_std_type,
            state_dependent_std=state_dependent_std,
            **kwargs,
        )
        torch.set_rng_state(rng_state)

        num_actor_obs = sum(obs[group].shape[-1] for group in obs_groups["policy"])
        num_critic_obs = sum(obs[group].shape[-1] for group in obs_groups["critic"])
        activation_module = resolve_nn_activation(activation)
        actor_layers: list[nn.Module] = [nn.Linear(num_actor_obs, actor_hidden_dims[0]), activation_module]
        for index in range(len(actor_hidden_dims) - 1):
            actor_layers.extend(
                [nn.Linear(actor_hidden_dims[index], actor_hidden_dims[index + 1]), activation_module]
            )
        actor_layers.extend([nn.LayerNorm(actor_hidden_dims[-1]), activation_module])
        if self.state_dependent_std:
            actor_layers.extend(
                [nn.Linear(actor_hidden_dims[-1], 2 * num_actions), nn.Unflatten(dim=-1, unflattened_size=(2, num_actions))]
            )
        else:
            actor_layers.append(nn.Linear(actor_hidden_dims[-1], num_actions))
        self.actor = nn.Sequential(*actor_layers)
        critic_layers: list[nn.Module] = [nn.Linear(num_critic_obs, critic_hidden_dims[0]), activation_module]
        for index in range(len(critic_hidden_dims)):
            if index == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[index], 1))
            else:
                critic_layers.extend(
                    [nn.Linear(critic_hidden_dims[index], critic_hidden_dims[index + 1]), activation_module]
                )
        self.critic = nn.Sequential(*critic_layers)
        print(f"Actor MLP (with LayerNorm): {self.actor}")

        if self.state_dependent_std:
            final_linear = self.actor[-2]
            torch.nn.init.zeros_(final_linear.weight[num_actions:])
            if self.noise_std_type == "scalar":
                torch.nn.init.constant_(final_linear.bias[num_actions:], init_noise_std)
            elif self.noise_std_type == "log":
                torch.nn.init.constant_(final_linear.bias[num_actions:], torch.log(torch.tensor(init_noise_std + 1.0e-7)))
