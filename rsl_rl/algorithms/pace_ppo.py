"""Clean-room PACE and STAR implementation for Extreme-RGMT Stage II."""

from __future__ import annotations

import copy
import math
import torch
import torch.nn as nn
from collections.abc import Iterator
from tensordict import TensorDict

from rsl_rl.pace_star import difficulty_conditioned_advantages, pace_consolidation_weight, select_star_pool

from .ppo import PPO


class PACEPPO(PPO):
    """PPO acquisition plus reference-policy consolidation and STAR resampling."""

    def __init__(
        self,
        *args: object,
        consolidation_base_weight: float = 0.3,
        consolidation_gain: float = 5.0,
        acquisition_ratio_reference: float = 0.6,
        acquisition_ratio_ema_beta: float = 0.99,
        star_enabled: bool = True,
        star_topk_fraction: float = 0.05,
        star_resample_fraction: float = 0.25,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        if self.policy.is_recurrent:
            raise ValueError("PACEPPO currently supports feed-forward policies only.")
        if self.rnd or self.symmetry:
            raise ValueError("PACEPPO does not combine RND or symmetry losses in this reproduction.")
        if not 0.0 <= consolidation_base_weight <= 1.0 or consolidation_gain < 0.0:
            raise ValueError("Invalid PACE consolidation coefficients.")
        if not 0.0 <= acquisition_ratio_reference <= 1.0:
            raise ValueError("acquisition_ratio_reference must be in [0, 1].")
        if not 0.0 <= acquisition_ratio_ema_beta < 1.0:
            raise ValueError("acquisition_ratio_ema_beta must be in [0, 1).")
        if not 0.0 <= star_resample_fraction <= 1.0:
            raise ValueError("star_resample_fraction must be in [0, 1].")

        self.consolidation_base_weight = consolidation_base_weight
        self.consolidation_gain = consolidation_gain
        self.acquisition_ratio_reference = acquisition_ratio_reference
        self.acquisition_ratio_ema_beta = acquisition_ratio_ema_beta
        self.star_enabled = star_enabled
        self.star_topk_fraction = star_topk_fraction
        self.star_resample_fraction = star_resample_fraction
        self.acquisition_ratio_ema = acquisition_ratio_reference
        self.consolidation_weight = consolidation_base_weight
        self.star_pool_indices = torch.empty(0, dtype=torch.long, device=self.device)
        self.star_pool_weights = torch.empty(0, device=self.device)
        self.star_high_fraction = 0.0

        self.reference_policy = copy.deepcopy(self.policy).to(self.device)
        self._freeze_reference_policy()

    def _freeze_reference_policy(self) -> None:
        self.reference_policy.eval()
        for parameter in self.reference_policy.parameters():
            parameter.requires_grad_(False)

    def sync_reference_policy(self, state_dict: dict | None = None) -> None:
        """Freeze the Stage-I policy, or restore the reference stored in Stage II."""
        self.reference_policy.load_state_dict(self.policy.state_dict() if state_dict is None else state_dict)
        self._freeze_reference_policy()

    def set_transition_metadata(
        self,
        *,
        acquisition_mask: torch.Tensor,
        reference_bin_id: torch.Tensor,
        difficulty_weight: torch.Tensor,
    ) -> None:
        self.transition.acquisition_mask = acquisition_mask.to(self.device).detach()
        self.transition.reference_bin_id = reference_bin_id.to(self.device).detach()
        self.transition.difficulty_weight = difficulty_weight.to(self.device).detach()

    def compute_returns(self, obs: TensorDict) -> None:
        last_values = self.policy.evaluate(obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam, normalize_advantage=False)
        raw_advantages = self.storage.returns - self.storage.values
        advantages, high = difficulty_conditioned_advantages(
            raw_advantages, self.storage.acquisition_mask, self.storage.difficulty_weight
        )
        self.storage.advantages.copy_(advantages)
        acquisition_count = int(self.storage.acquisition_mask.sum().item())
        self.star_high_fraction = float(high.sum().item() / max(acquisition_count, 1))

        if self.star_enabled:
            self.star_pool_indices, self.star_pool_weights = select_star_pool(
                raw_advantages,
                self.storage.acquisition_mask,
                self.storage.difficulty_weight,
                self.storage.reference_bin_id,
                self.storage.dones,
                topk_fraction=self.star_topk_fraction,
            )
        else:
            self.star_pool_indices = torch.empty(0, dtype=torch.long, device=self.device)
            self.star_pool_weights = torch.empty(0, device=self.device)

        valid = ~self.storage.dones.bool()
        acquisition_valid = (valid & self.storage.acquisition_mask).sum().float()
        consolidation_valid = (valid & ~self.storage.acquisition_mask).sum().float()
        counts = torch.stack((acquisition_valid, consolidation_valid)).to(self.device)
        if self.is_multi_gpu:
            torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
        ratio = float((counts[0] / counts.sum().clamp_min(1.0)).item())
        self.acquisition_ratio_ema, self.consolidation_weight = pace_consolidation_weight(
            ratio,
            self.acquisition_ratio_ema,
            beta=self.acquisition_ratio_ema_beta,
            base_weight=self.consolidation_base_weight,
            gain=self.consolidation_gain,
            ratio_reference=self.acquisition_ratio_reference,
        )
        self._latest_acquisition_ratio = ratio

    def _mini_batch_indices(self) -> Iterator[torch.Tensor]:
        batch_size = self.storage.num_envs * self.storage.num_transitions_per_env
        mini_batch_size = batch_size // self.num_mini_batches
        usable = mini_batch_size * self.num_mini_batches
        acquisition_flat = self.storage.acquisition_mask.flatten()
        for _ in range(self.num_learning_epochs):
            indices = torch.randperm(batch_size, device=self.device)[:usable]
            for batch_id in range(self.num_mini_batches):
                batch = indices[batch_id * mini_batch_size : (batch_id + 1) * mini_batch_size].clone()
                if self.star_pool_indices.numel() > 0 and self.star_resample_fraction > 0.0:
                    acquisition_positions = acquisition_flat[batch].nonzero(as_tuple=False).squeeze(-1)
                    resample_count = min(
                        acquisition_positions.numel(),
                        max(math.floor(self.star_resample_fraction * acquisition_positions.numel()), 1),
                    )
                    if resample_count > 0:
                        replace_positions = acquisition_positions[
                            torch.randperm(acquisition_positions.numel(), device=self.device)[:resample_count]
                        ]
                        selected = torch.multinomial(self.star_pool_weights, resample_count, replacement=True)
                        batch[replace_positions] = self.star_pool_indices[selected]
                yield batch

    def update(self) -> dict[str, float]:
        observations = self.storage.observations.flatten(0, 1)
        actions = self.storage.actions.flatten(0, 1)
        values = self.storage.values.flatten(0, 1)
        returns = self.storage.returns.flatten(0, 1)
        old_log_prob = self.storage.actions_log_prob.flatten(0, 1)
        advantages = self.storage.advantages.flatten(0, 1)
        old_mu = self.storage.mu.flatten(0, 1)
        old_sigma = self.storage.sigma.flatten(0, 1)
        acquisition = self.storage.acquisition_mask.flatten()

        totals = {"value_function": 0.0, "surrogate": 0.0, "entropy": 0.0, "consolidation": 0.0}
        update_count = 0
        for batch_idx in self._mini_batch_indices():
            obs_batch = observations[batch_idx]
            actions_batch = actions[batch_idx]
            acquisition_batch = acquisition[batch_idx]
            consolidation_batch = ~acquisition_batch

            self.policy.act(obs_batch)
            actions_log_prob = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(obs_batch)
            mu_batch = self.policy.action_mean
            sigma_batch = self.policy.action_std
            entropy_batch = self.policy.entropy

            if bool(acquisition_batch.any()):
                old_log = old_log_prob[batch_idx][acquisition_batch].squeeze(-1)
                ratio = torch.exp(actions_log_prob[acquisition_batch] - old_log)
                advantage = advantages[batch_idx][acquisition_batch].squeeze(-1)
                surrogate = -advantage * ratio
                clipped = -advantage * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
                surrogate_loss = torch.maximum(surrogate, clipped).mean()

                target_value = values[batch_idx][acquisition_batch]
                target_return = returns[batch_idx][acquisition_batch]
                if self.use_clipped_value_loss:
                    value_clipped = target_value + (value_batch[acquisition_batch] - target_value).clamp(
                        -self.clip_param, self.clip_param
                    )
                    value_loss = torch.maximum(
                        (value_batch[acquisition_batch] - target_return).pow(2),
                        (value_clipped - target_return).pow(2),
                    ).mean()
                else:
                    value_loss = (target_return - value_batch[acquisition_batch]).pow(2).mean()
                entropy = entropy_batch[acquisition_batch].mean()

                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        old_sigma_batch = old_sigma[batch_idx][acquisition_batch]
                        old_mu_batch = old_mu[batch_idx][acquisition_batch]
                        current_sigma = sigma_batch[acquisition_batch]
                        current_mu = mu_batch[acquisition_batch]
                        kl = torch.sum(
                            torch.log(current_sigma / old_sigma_batch + 1.0e-5)
                            + (old_sigma_batch.square() + (old_mu_batch - current_mu).square())
                            / (2.0 * current_sigma.square())
                            - 0.5,
                            dim=-1,
                        ).mean()
                        if self.is_multi_gpu:
                            torch.distributed.all_reduce(kl, op=torch.distributed.ReduceOp.SUM)
                            kl /= self.gpu_world_size
                        if kl > self.desired_kl * 2.0:
                            self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
                        elif 0.0 < kl < self.desired_kl / 2.0:
                            self.learning_rate = min(1.0e-2, self.learning_rate * 1.5)
                        for group in self.optimizer.param_groups:
                            group["lr"] = self.learning_rate
            else:
                surrogate_loss = mu_batch.sum() * 0.0
                value_loss = value_batch.sum() * 0.0
                entropy = entropy_batch.sum() * 0.0

            if bool(consolidation_batch.any()):
                with torch.inference_mode():
                    reference_actions = self.reference_policy.act_inference(obs_batch[consolidation_batch])
                consolidation_loss = nn.functional.mse_loss(
                    mu_batch[consolidation_batch], reference_actions, reduction="mean"
                )
            else:
                consolidation_loss = mu_batch.sum() * 0.0

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy
                + self.consolidation_weight * consolidation_loss
            )
            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            totals["value_function"] += value_loss.item()
            totals["surrogate"] += surrogate_loss.item()
            totals["entropy"] += entropy.item()
            totals["consolidation"] += consolidation_loss.item()
            update_count += 1

        self.storage.clear()
        for key in totals:
            totals[key] /= max(update_count, 1)
        totals.update({
            "pace_acquisition_ratio": self._latest_acquisition_ratio,
            "pace_acquisition_ratio_ema": self.acquisition_ratio_ema,
            "pace_consolidation_weight": self.consolidation_weight,
            "star_high_fraction": self.star_high_fraction,
            "star_pool_fraction": float(
                self.star_pool_indices.numel() / max(self.storage.num_envs * self.storage.num_transitions_per_env, 1)
            ),
        })
        return totals
