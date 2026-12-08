"""inpainting 목표: 이전 chunk 에서 온 목표 Y, 일치 가중치 W (RTC soft mask), 가중 cost.

chunk 는 정규화 [-1, 1] 공간이다. chunk index j 는 시각 (생성 시작 t_c) − o + j 에 대응한다 (o = n_obs_steps − 1).
"""
import math

import torch


class InpaintingTarget:
    """이전 chunk 에서 온 목표 Y [H, Da], 일치 가중치 W [H], 확정 구간 길이 (index 0 … frozen_count−1)."""

    def __init__(self, prefix_actions, prefix_weights, frozen_count):
        self._prefix_actions = prefix_actions
        self._prefix_weights = prefix_weights
        self._frozen_count = frozen_count

    @property
    def prefix_actions(self):
        return self._prefix_actions

    @property
    def prefix_weights(self):
        return self._prefix_weights

    @property
    def frozen_count(self):
        return self._frozen_count


def build_prefix_weights(horizon, frozen_count, overlap_end_index):
    """일치 가중치 W [H] (RTC soft mask): 확정 구간 1, overlap_end 까지 RTC 식 지수 감쇠, 이후 0."""
    prefix_weights = torch.zeros(horizon)
    prefix_weights[:frozen_count] = 1.0
    decay_length = overlap_end_index + 1 - (frozen_count - 1)
    for action_index in range(frozen_count, overlap_end_index + 1):
        decay_ratio = (overlap_end_index + 1 - action_index) / decay_length
        prefix_weights[action_index] = decay_ratio * (math.exp(decay_ratio) - 1.0) / (math.e - 1.0)
    return prefix_weights


def weighted_inpainting_cost(clean_samples, target):
    """particle 별 가중 제곱오차 c_i = Σ_j W_j ‖Y_j − x̂_{i,j}‖² / Σ_j W_j, [N, H, Da] → [N]."""
    squared_error = ((clean_samples - target.prefix_actions.unsqueeze(0)) ** 2).sum(dim=-1)
    return (squared_error * target.prefix_weights.unsqueeze(0)).sum(dim=-1) / target.prefix_weights.sum()
