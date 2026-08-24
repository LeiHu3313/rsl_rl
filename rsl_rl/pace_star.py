"""Simulator-independent tensor utilities for Extreme-RGMT PACE/STAR."""

from __future__ import annotations

import math
import torch


def pace_consolidation_weight(
    acquisition_ratio: float,
    previous_ema: float,
    *,
    beta: float = 0.99,
    base_weight: float = 0.3,
    gain: float = 5.0,
    ratio_reference: float = 0.6,
) -> tuple[float, float]:
    """Apply equations (18)-(19) from Extreme-RGMT and return ``(EMA, weight)``."""
    ema = beta * previous_ema + (1.0 - beta) * acquisition_ratio
    weight = min(1.0, base_weight + gain * max(0.0, ema - ratio_reference))
    return ema, weight


def difficulty_conditioned_advantages(
    raw_advantages: torch.Tensor,
    acquisition_mask: torch.Tensor,
    difficulty_weight: torch.Tensor,
    *,
    eps: float = 1.0e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize acquisition advantages independently for ``w > 1`` and ``w <= 1``."""
    raw = raw_advantages.squeeze(-1)
    acquisition = acquisition_mask.squeeze(-1).bool()
    difficulty = difficulty_weight.squeeze(-1)
    high = acquisition & (difficulty > 1.0)
    remaining = acquisition & ~high
    normalized = torch.zeros_like(raw)
    for group in (high, remaining):
        values = raw[group]
        if values.numel() > 0:
            normalized[group] = (values - values.mean()) / (values.std(unbiased=False) + eps)
    return normalized.unsqueeze(-1), high.unsqueeze(-1)


def rollout_fragment_ids(dones: torch.Tensor) -> torch.Tensor:
    """Assign unique IDs to maximal per-environment fragments separated by done."""
    terminal = dones.squeeze(-1).bool()
    time_steps, num_envs = terminal.shape
    starts = torch.zeros_like(terminal, dtype=torch.long)
    if time_steps > 1:
        starts[1:] = terminal[:-1].long()
    local_ids = torch.cumsum(starts, dim=0)
    env_offsets = torch.arange(num_envs, device=dones.device, dtype=torch.long) * time_steps
    return (local_ids + env_offsets.unsqueeze(0)).unsqueeze(-1)


def select_star_pool(
    raw_advantages: torch.Tensor,
    acquisition_mask: torch.Tensor,
    difficulty_weight: torch.Tensor,
    reference_bin_id: torch.Tensor,
    dones: torch.Tensor,
    *,
    topk_fraction: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return flattened pool indices and paper-defined fragment difficulty weights."""
    if not 0.0 < topk_fraction <= 1.0:
        raise ValueError("STAR topk_fraction must be in (0, 1].")
    raw = raw_advantages.squeeze(-1)
    acquisition = acquisition_mask.squeeze(-1).bool()
    difficulty = difficulty_weight.squeeze(-1)
    bins = reference_bin_id.squeeze(-1).long()
    fragments = rollout_fragment_ids(dones).squeeze(-1)
    high = acquisition & (difficulty > 1.0) & (bins >= 0)
    if not bool(high.any()):
        empty = torch.empty(0, dtype=torch.long, device=raw.device)
        return empty, torch.empty(0, dtype=raw.dtype, device=raw.device)

    selected_fragments: list[torch.Tensor] = []
    for bin_id in torch.unique(bins[high]):
        bin_mask = high & (bins == bin_id)
        candidates = torch.unique(fragments[bin_mask])
        scores = torch.stack([raw[bin_mask & (fragments == fragment)].mean() for fragment in candidates])
        keep = max(math.ceil(topk_fraction * candidates.numel()), 1)
        selected_fragments.append(candidates[torch.topk(scores, k=keep, largest=True).indices])

    selected = torch.unique(torch.cat(selected_fragments))
    pool_mask = acquisition & torch.isin(fragments, selected)
    pool_indices = pool_mask.flatten().nonzero(as_tuple=False).squeeze(-1)
    fragment_score = torch.zeros_like(difficulty)
    for fragment in selected:
        fragment_mask = acquisition & (fragments == fragment)
        fragment_score[fragment_mask] = difficulty[fragment_mask].mean()
    pool_weights = fragment_score.flatten()[pool_indices].clamp_min(1.0e-12)
    pool_weights = pool_weights / pool_weights.sum()
    return pool_indices, pool_weights
