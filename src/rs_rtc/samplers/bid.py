"""BID 비교군 (arXiv 2408.17355, 저자 코드 bid_diffusion/diffusion_policy/sampler/multi.py 의 bidirectional_sampler).

약한 모델이 없으므로 negative 항은 쓰지 않는다 (weak=None 경로).
1. batch N 개 chunk 를 독립 생성 (거리는 비정규화 행동 공간에서 계산)
2. 후방: 이전 chunk 와 겹침 구간 index o−1 … H−s−1 의 시점별 L2 거리에 β^t 가중 → 상위 N // num_mode 개 유지
3. positive: 유지된 후보끼리 chunk 평균 L2 거리, 가까운 K // 2 개 (자기 자신 제외) 평균
4. 점수 = 후방 × ratio + positive × (1 − ratio), ratio = (H·β)² / ((H·β)² + s²) → 최소 선택
executor 의 일치 가중치 (prefix_weights) 는 쓰지 않는다.
"""
import torch

from rs_rtc.samplers.base import DdimChunkSampler, weighted_inpainting_cost


def euclidean_distance(source, target):
    """저자 metric.euclidean_distance (reduction='none'): 시점별 L2 거리 [..., T]."""
    return torch.norm(source - target, dim=-1)


class BidSampler(DdimChunkSampler):
    """생성 후 선택: 후방 필터 + positive (다수결) 항."""

    def __init__(self, denoiser, schedule, horizon, action_dim, time_embed_dim, eta, action_normalizer,
                 first_action_index, execute_steps, beta=0.5, num_mode=3):
        super().__init__(denoiser, schedule, horizon, action_dim, time_embed_dim, eta)
        self._action_normalizer = action_normalizer
        self._first_action_index = first_action_index
        self._execute_steps = execute_steps
        self._beta = beta
        self._num_mode = num_mode

    @property
    def beta(self):
        return self._beta

    @property
    def num_mode(self):
        return self._num_mode

    def positive_distance(self, candidates):
        """후보 [K, H, D] 끼리 chunk 평균 거리 → 가까운 K // 2 개 (자기 자신 제외) 평균 [K]."""
        candidate_count = candidates.shape[0]
        pairwise_distance = euclidean_distance(candidates.unsqueeze(0), candidates.unsqueeze(1)).mean(dim=-1)
        nearest_count = candidate_count // 2 + 1
        nearest_values, _ = torch.topk(pairwise_distance, k=nearest_count, largest=False, dim=-1)
        return nearest_values[:, 1:].mean(dim=-1)

    def backward_distance(self, raw_chunks, raw_prior):
        """겹침 구간 index o−1 … H−s−1 의 β^t 가중 (정규화) 시점별 L2 거리 합 [N]."""
        start_overlap = self._first_action_index
        end_overlap = self._horizon - self._execute_steps
        step_distance = euclidean_distance(raw_chunks[:, start_overlap:end_overlap],
                                           raw_prior[start_overlap:end_overlap])
        decay_weights = torch.tensor([self._beta ** step for step in range(end_overlap - start_overlap)])
        decay_weights = decay_weights / decay_weights.sum()
        return (step_distance * decay_weights).sum(dim=-1)

    def generate(self, global_cond, target, generator):
        normalized_chunks = self.sample(global_cond.expand(self.batch_size, -1), generator)
        raw_chunks = self._action_normalizer.unnormalize(normalized_chunks)
        stats = {"denoiser_calls": self.schedule.num_inference_steps}

        # 첫 chunk: 후방 없이 전체 후보에서 positive 최소 (ratio = 0)
        if target is None:
            best_index = int(self.positive_distance(raw_chunks).argmin())
            return normalized_chunks[best_index], stats

        # 후방 거리 상위 N // num_mode 개 유지
        raw_prior = self._action_normalizer.unnormalize(target.prefix_actions)
        backward_distance = self.backward_distance(raw_chunks, raw_prior)
        keep_count = normalized_chunks.shape[0] // self._num_mode
        kept_indices = backward_distance.argsort()[:keep_count]

        # 후방·positive 균형 점수 최소 선택
        ratio = (self._horizon * self._beta) ** 2 / ((self._horizon * self._beta) ** 2 + self._execute_steps ** 2)
        scores = (backward_distance[kept_indices] * ratio
                  + self.positive_distance(raw_chunks[kept_indices]) * (1 - ratio))
        best_index = int(kept_indices[scores.argmin()])

        # 공통 지표용 가중 cost (선택에는 쓰지 않음)
        stats["selected_cost"] = float(weighted_inpainting_cost(normalized_chunks[best_index:best_index + 1],
                                                                target)[0])
        return normalized_chunks[best_index], stats
