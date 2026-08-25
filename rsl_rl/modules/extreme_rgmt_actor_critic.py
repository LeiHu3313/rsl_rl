"""Extreme-RGMT history/reference actor with an asymmetric MLP critic."""

from __future__ import annotations

import torch
import torch.nn as nn
from collections.abc import Sequence
from tensordict import TensorDict

from rsl_rl.networks import MLP
from rsl_rl.utils import resolve_nn_activation

from .actor_critic import ActorCritic


class FiniteScalarQuantizer(nn.Module):
    """Straight-through scalar quantization on a bounded uniform grid.

    Extreme-RGMT specifies FSQ after command aggregation but does not publish
    its per-dimension levels.  ``levels`` is therefore an explicit
    reproduction choice instead of a hidden constant.
    """

    def __init__(self, levels: int) -> None:
        super().__init__()
        if levels < 2:
            raise ValueError(f"FSQ requires at least two levels; got {levels}.")
        self.levels = levels

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        bounded = torch.tanh(values)
        scaled = 0.5 * (bounded + 1.0) * (self.levels - 1)
        quantized = 2.0 * torch.round(scaled) / (self.levels - 1) - 1.0
        return bounded + (quantized - bounded).detach()


def _encoder(input_dim: int, dimensions: Sequence[int], activation: str) -> nn.Sequential:
    if not dimensions:
        raise ValueError("Encoder dimensions cannot be empty.")
    layers: list[nn.Module] = []
    previous = input_dim
    for index, width in enumerate(dimensions):
        layers.append(nn.Linear(previous, width))
        if index + 1 < len(dimensions):
            layers.append(resolve_nn_activation(activation))
        previous = width
    return nn.Sequential(*layers)


class ExtremeRGMTActor(nn.Module):
    """Dynamics-guided command encoder from Sec. IV-A of Extreme-RGMT."""

    def __init__(
        self,
        num_actions: int,
        proprioception_dim: int = 64,
        reference_token_dim: int = 38,
        history_length: int = 10,
        reference_window_length: int = 21,
        state_encoder_dims: Sequence[int] = (128, 64),
        action_encoder_dims: Sequence[int] = (64, 64),
        command_encoder_dims: Sequence[int] = (128, 64),
        actor_hidden_dims: Sequence[int] = (1024, 1024, 512, 256),
        activation: str = "elu",
        history_num_layers: int = 2,
        attention_num_heads: int = 4,
        fsq_num_tokens: int = 2,
        fsq_token_dim: int = 32,
        fsq_levels: int = 8,
    ) -> None:
        super().__init__()
        if history_length <= 0 or reference_window_length <= 0:
            raise ValueError("History and reference-window lengths must be positive.")
        if history_num_layers <= 0 or attention_num_heads <= 0:
            raise ValueError("Transformer layers and attention heads must be positive.")
        model_dims = {state_encoder_dims[-1], action_encoder_dims[-1], command_encoder_dims[-1]}
        if len(model_dims) != 1:
            raise ValueError("State, action, and command encoders must share one output dimension.")
        self.model_dim = model_dims.pop()
        if self.model_dim % attention_num_heads != 0:
            raise ValueError("Encoder output dimension must be divisible by attention_num_heads.")
        if fsq_num_tokens * fsq_token_dim != self.model_dim:
            raise ValueError("FSQ token count times token dimension must equal the encoder output dimension.")

        self.num_actions = num_actions
        self.proprioception_dim = proprioception_dim
        self.reference_token_dim = reference_token_dim
        self.history_length = history_length
        self.reference_window_length = reference_window_length
        self.policy_observation_dim = (
            history_length * proprioception_dim
            + history_length * num_actions
            + reference_window_length * reference_token_dim
        )

        self.state_encoder = _encoder(proprioception_dim, state_encoder_dims, activation)
        self.action_encoder = _encoder(num_actions, action_encoder_dims, activation)
        self.command_encoder = _encoder(reference_token_dim, command_encoder_dims, activation)
        self.state_norm = nn.LayerNorm(self.model_dim)
        self.action_norm = nn.LayerNorm(self.model_dim)
        self.command_norm = nn.LayerNorm(self.model_dim)
        self.reference_position = nn.Parameter(torch.zeros(reference_window_length, self.model_dim))
        nn.init.normal_(self.reference_position, std=0.02)

        history_layer = nn.TransformerEncoderLayer(
            d_model=self.model_dim,
            nhead=attention_num_heads,
            dim_feedforward=4 * self.model_dim,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.history_encoder = nn.TransformerEncoder(
            history_layer, num_layers=history_num_layers, enable_nested_tensor=False
        )
        self.cross_attention = nn.MultiheadAttention(
            self.model_dim, attention_num_heads, batch_first=True
        )
        self.fsq_num_tokens = fsq_num_tokens
        self.fsq_token_dim = fsq_token_dim
        self.fsq = FiniteScalarQuantizer(fsq_levels)
        self.actor = MLP(
            proprioception_dim + num_actions + self.model_dim,
            num_actions,
            list(actor_hidden_dims),
            activation,
        )

    def split_observation(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if observation.shape[-1] != self.policy_observation_dim:
            raise ValueError(
                f"Extreme-RGMT policy observation has width {observation.shape[-1]}; "
                f"expected {self.policy_observation_dim}."
            )
        state_end = self.history_length * self.proprioception_dim
        action_end = state_end + self.history_length * self.num_actions
        state_history = observation[..., :state_end].reshape(
            *observation.shape[:-1], self.history_length, self.proprioception_dim
        )
        action_history = observation[..., state_end:action_end].reshape(
            *observation.shape[:-1], self.history_length, self.num_actions
        )
        reference_window = observation[..., action_end:].reshape(
            *observation.shape[:-1], self.reference_window_length, self.reference_token_dim
        )
        return state_history, action_history, reference_window

    def encode_command(self, observation: torch.Tensor) -> torch.Tensor:
        state_history, action_history, reference_window = self.split_observation(observation)
        state_tokens = self.state_norm(self.state_encoder(state_history))
        action_tokens = self.action_norm(self.action_encoder(action_history))

        interleaved = torch.stack((action_tokens, state_tokens), dim=-2).flatten(-3, -2)
        sequence_length = interleaved.shape[-2]
        causal_mask = torch.triu(
            torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=observation.device), diagonal=1
        )
        history = self.history_encoder(interleaved, mask=causal_mask)[..., -1:, :]

        reference = self.command_norm(self.command_encoder(reference_window))
        reference = reference + self.reference_position
        aggregated, _ = self.cross_attention(history, reference, reference, need_weights=False)
        tokens = aggregated.squeeze(-2).reshape(
            *aggregated.shape[:-2], self.fsq_num_tokens, self.fsq_token_dim
        )
        return self.fsq(tokens).flatten(-2)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        state_history, action_history, _ = self.split_observation(observation)
        command = self.encode_command(observation)
        actor_input = torch.cat((state_history[..., -1, :], action_history[..., -1, :], command), dim=-1)
        return self.actor(actor_input)


class ExtremeRGMTActorCritic(ActorCritic):
    """RSL-RL adapter for the paper actor and asymmetric privileged critic."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        actor_hidden_dims: Sequence[int] = (1024, 1024, 512, 256),
        critic_hidden_dims: Sequence[int] = (1024, 1024, 512, 512),
        activation: str = "elu",
        **kwargs: object,
    ) -> None:
        if actor_obs_normalization:
            raise ValueError("Extreme-RGMT uses branch LayerNorm, not empirical actor-observation normalization.")
        actor_keys = (
            "proprioception_dim",
            "reference_token_dim",
            "history_length",
            "reference_window_length",
            "state_encoder_dims",
            "action_encoder_dims",
            "command_encoder_dims",
            "history_num_layers",
            "attention_num_heads",
            "fsq_num_tokens",
            "fsq_token_dim",
            "fsq_levels",
        )
        actor_kwargs = {key: kwargs[key] for key in actor_keys if key in kwargs}
        base_kwargs = {key: value for key, value in kwargs.items() if key not in actor_keys}
        if base_kwargs.get("state_dependent_std"):
            raise ValueError("ExtremeRGMTActorCritic does not support state-dependent action noise.")
        # Construct the standard critic and Gaussian action distribution.  The
        # placeholder actor is immediately replaced with the paper module.
        super().__init__(
            obs,
            obs_groups,
            num_actions,
            actor_obs_normalization=False,
            critic_obs_normalization=critic_obs_normalization,
            actor_hidden_dims=[1],
            critic_hidden_dims=list(critic_hidden_dims),
            activation=activation,
            **base_kwargs,
        )
        self.actor = ExtremeRGMTActor(
            num_actions=num_actions,
            actor_hidden_dims=actor_hidden_dims,
            activation=activation,
            **actor_kwargs,
        )
        num_actor_obs = sum(obs[group].shape[-1] for group in obs_groups["policy"])
        if num_actor_obs != self.actor.policy_observation_dim:
            raise ValueError(
                f"Policy observation width {num_actor_obs} does not match the Extreme-RGMT actor contract "
                f"{self.actor.policy_observation_dim}."
            )
