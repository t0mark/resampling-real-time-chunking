"""저자 BID (bid_diffusion/diffusion_policy/sampler/multi.py 의 bidirectional_sampler) 이식, 약한 모델 없음 (weak=None).

1. 강한 모델로 N 개 생성 (비정규화 행동 공간에서 거리 계산, 저자 코드와 동일)
2. 후방: 이전 chunk 와 겹침 구간 [o-1, H-1-s] 거리 ‖·‖ 에 β^t 가중 → 상위 N//num_mode 개만 유지
3. 전방(positive): 유지된 후보끼리 평균 거리, 가까운 topk=K//2+1 (자기 자신 제외) 평균
4. 점수 = 후방 × ratio + positive × (1−ratio), ratio = (H·β)² / ((H·β)² + s²) → 최소 선택
"""
import torch

from rs_rtc.samplers.base import DdimChunkSampler, weighted_inpainting_cost


def euclidean_distance(source, target):
    """저자 metric.euclidean_distance (reduction='none'): 시점별 L2 거리."""
    return torch.norm(source - target, dim=-1)


class AuthorBidSampler(DdimChunkSampler):
    def __init__(self, denoiser, schedule, horizon, action_dim, time_embed_dim, eta, action_normalizer,
                 first_action_index, execute_steps, beta=0.5, num_mode=3):
        super().__init__(denoiser, schedule, horizon, action_dim, time_embed_dim, eta)
        self._action_normalizer = action_normalizer
        self._first_action_index = first_action_index
        self._execute_steps = execute_steps
        self._beta = beta
        self._num_mode = num_mode

    def positive_distance(self, candidates):
        """후보 [K, H, D] 끼리 평균 거리 → 가까운 topk (자기 자신 제외) 평균 [K]."""
        candidate_count = candidates.shape[0]
        pairwise = euclidean_distance(candidates.unsqueeze(0), candidates.unsqueeze(1)).mean(dim=-1)
        topk = candidate_count // 2 + 1
        values, _ = torch.topk(pairwise, k=topk, largest=False, dim=-1)
        return values[:, 1:].mean(dim=-1)

    def generate(self, global_cond, target, generator):
        normalized_chunks = self.sample(global_cond.expand(self.batch_size, -1), generator)
        raw_chunks = self._action_normalizer.unnormalize(normalized_chunks)
        stats = {"denoiser_calls": self.schedule.num_inference_steps}

        # 첫 chunk: 후방 없이 positive 만 (ratio = 0)
        if target is None:
            best_index = int(self.positive_distance(raw_chunks).argmin())
            return normalized_chunks[best_index], stats

        # 후방 일관성: 겹침 구간 β^t 가중 거리
        start_overlap = self._first_action_index
        end_overlap = self.horizon - self._execute_steps
        raw_prior = self._action_normalizer.unnormalize(target.prefix_actions)
        backward_raw = euclidean_distance(raw_chunks[:, start_overlap:end_overlap], raw_prior[start_overlap:end_overlap])
        decay_weights = torch.tensor([self._beta ** step for step in range(end_overlap - start_overlap)])
        decay_weights = decay_weights / decay_weights.sum()
        backward_distance = (backward_raw * decay_weights).sum(dim=-1)

        # 후방 상위 N//num_mode 개 유지
        keep_count = normalized_chunks.shape[0] // self._num_mode
        kept_indices = backward_distance.argsort()[:keep_count]

        # 후방·전방 균형 후 최소 선택
        ratio = (self.horizon * self._beta) ** 2 / ((self.horizon * self._beta) ** 2 + self._execute_steps ** 2)
        scores = backward_distance[kept_indices] * ratio + self.positive_distance(raw_chunks[kept_indices]) * (1 - ratio)
        best_index = int(kept_indices[scores.argmin()])
        stats["selected_cost"] = float(weighted_inpainting_cost(normalized_chunks[best_index:best_index + 1], target)[0])
        return normalized_chunks[best_index], stats

    @property
    def horizon(self):
        return self._horizon
