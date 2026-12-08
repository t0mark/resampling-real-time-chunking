"""제안 방법 RS-RTC: RTC 의 inpainting 목적을 역전파 없이 particle resampling 으로 푼다.

particle N 개를 고정 batch 로 함께 역확산한다. step k 마다
    1. ε̂ = UNet(x_t) (고정 batch N, 역전파 없음)
    2. x̂_0 추정, 목표 cost c_i = Σ W_j ‖Y_j − x̂_{i,j}‖² / Σ W_j (W: RTC soft mask)
    3. potential G_k = −λ_k c_i, 증분 log-weight = G_k − G_{k−1}
       RTC 가이던스를 likelihood −(κ_k/2) Σ W_j ‖Y_j − x̂_j‖² 로 보고 λ_k = κ_k Σ W / 2,
       κ_k = min(1/r², β τ/(1−τ)) (= RTC velocity 가중치 min(β, (1−τ)/τ · 1/r²) × τ/(1−τ))
    4. ESS < γN 이면 systematic resampling, log-weight 초기화 (마지막 step 제외)
    5. DDIM 갱신 (η > 0 이면 복제 particle 이 갈라짐)
마지막에 최종 가중치 (마지막 potential 을 최종 cost 로 교체) 에 비례해 particle 1 개를 추출한다.
"""
import torch

from rs_rtc.ddim import DdimChunkSampler
from rs_rtc.inpainting import weighted_inpainting_cost


def systematic_resample(normalized_weights, generator):
    """systematic resampling: 정규화 가중치 [N] → 조상 index [N]."""
    particle_count = normalized_weights.shape[0]
    offsets = (torch.rand(1, generator=generator) + torch.arange(particle_count)) / particle_count
    cumulative_weights = torch.cumsum(normalized_weights, dim=0)
    cumulative_weights[-1] = 1.0
    return torch.searchsorted(cumulative_weights, offsets).clamp(max=particle_count - 1)


class RsRtcSampler(DdimChunkSampler):
    """Resampling 기반 RTC."""

    def __init__(self, denoiser, schedule, horizon, action_dim, eta, guidance_weight, ess_threshold):
        super().__init__(denoiser, schedule, horizon, action_dim, eta)
        self._guidance_weight = guidance_weight
        self._ess_threshold = ess_threshold

    def potential_scale(self, step_index, target):
        """RTC 가이던스 가중치 β 를 potential 계수로 환산한 λ_k = κ_k Σ W / 2."""
        alpha_cumprod, _ = self.schedule.alpha_cumprod_pair(step_index)
        signal_scale = float(alpha_cumprod.sqrt())
        noise_scale = float((1.0 - alpha_cumprod).sqrt())
        flow_time = signal_scale / (signal_scale + noise_scale)
        inverse_r2 = (flow_time ** 2 + (1.0 - flow_time) ** 2) / (1.0 - flow_time) ** 2
        inverse_variance = min(inverse_r2, self._guidance_weight * flow_time / (1.0 - flow_time))
        return inverse_variance * float(target.prefix_weights.sum()) / 2.0

    def generate(self, global_cond, target, generator):
        # 목표가 없으면 (첫 chunk) 표준 DDIM
        self._last_candidates = None
        if target is None:
            return super().generate(global_cond, target, generator)

        particle_count = self.batch_size
        batch_cond = global_cond.expand(particle_count, -1)
        noisy_sample = self.initial_noise(particle_count, generator)
        log_weights = torch.zeros(particle_count)
        previous_potential = torch.zeros(particle_count)
        step_count = self.schedule.num_inference_steps
        resample_count = 0
        ess_history = []
        step_scale = 0.0

        for step_index in range(step_count):
            # 1~2. 노이즈 예측, 끝점 추정, 목표 cost
            epsilon = self.denoiser(noisy_sample, self.timestep_batch(step_index, particle_count), batch_cond)
            clean_sample = self.schedule.predict_clean_sample(noisy_sample, epsilon, step_index)
            step_scale = self.potential_scale(step_index, target)
            current_potential = -step_scale * weighted_inpainting_cost(clean_sample, target)

            # 3. 증분 log-weight
            log_weights = log_weights + current_potential - previous_potential
            previous_potential = current_potential

            # 4. ESS 확인 후 resampling (마지막 step 제외)
            normalized_weights = torch.softmax(log_weights, dim=0)
            effective_sample_size = float(1.0 / (normalized_weights ** 2).sum())
            ess_history.append(round(effective_sample_size, 1))
            if step_index < step_count - 1 and effective_sample_size < self._ess_threshold * particle_count:
                ancestor_indices = systematic_resample(normalized_weights, generator)
                clean_sample = clean_sample[ancestor_indices]
                epsilon = epsilon[ancestor_indices]
                previous_potential = previous_potential[ancestor_indices]
                log_weights = torch.zeros(particle_count)
                resample_count += 1

            # 5. DDIM 갱신
            noisy_sample = self.schedule.step_from_clean(clean_sample, epsilon, step_index, self._eta, generator)

        # 최종 가중치 (마지막 potential 을 최종 cost 로 교체) 비례 추출
        final_costs = weighted_inpainting_cost(noisy_sample, target)
        final_log_weights = log_weights - previous_potential - step_scale * final_costs
        selected_index = int(torch.multinomial(torch.softmax(final_log_weights, dim=0), 1, generator=generator))
        self._last_candidates = noisy_sample.clone()
        unique_particle_count = int(torch.unique(noisy_sample.flatten(start_dim=1), dim=0).shape[0])
        return noisy_sample[selected_index], {"denoiser_calls": step_count, "resample_count": resample_count,
                                              "selected_cost": float(final_costs[selected_index]),
                                              "unique_particles": unique_particle_count,
                                              "min_ess": min(ess_history)}
