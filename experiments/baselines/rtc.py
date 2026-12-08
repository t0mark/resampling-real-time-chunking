"""RTC 비교군 (arXiv 2506.07339): 원 논문 공식 코드 (real-time-chunking-kinetix, realtime_action) 의 역전파(VJP)
가이던스를 DDIM 에 그대로 옮긴 형태. batch 1, CPU 또는 CUDA autograd.

VP 상태 x_t = √ᾱ x_0 + √(1−ᾱ) ε 를 flow 상태로 바꿔 계산한다 (τ: 0 = 노이즈, 1 = 데이터):
    s = √ᾱ + √(1−ᾱ),  x_τ = x_t / s,  τ = √ᾱ / s
    x̂_1 = x̂_0 (clip 없음),  c = W ⊙ (Y − x̂_1),  J_τᵀ c = s · (∂x̂_0/∂x_t)ᵀ c
    w = min(β, (1−τ)/τ · (τ² + (1−τ)²) / (1−τ)²)
    v' = v + w J_τᵀ c  →  x̂_0' = x̂_0 + (1−τ) w J_τᵀ c
x̂_0' 와 일치하는 ε' = (x_t − √ᾱ x̂_0') / √(1−ᾱ) 로 DDIM 갱신한다.

UNet 계산만 지정 장치에서 수행하고, 노이즈 생성과 DDIM 갱신은 CPU 에서 수행한다 (장치와 무관하게 같은 난수열).
use_cuda_graph 이면 가이던스 step (forward + VJP) 과 가이던스 없는 step 을 CUDA Graph 로 1회 캡처해 재생한다.
"""
import torch

from rs_rtc.ddim import DdimChunkSampler

from experiments.policies.diffusion_unet import sinusoidal_time_features
from experiments.utils.cuda_graph import CudaGraphFunction


class RtcPaperSampler(DdimChunkSampler):
    """역전파 가이던스 RTC (batch 1, CPU 또는 CUDA)."""

    def __init__(self, unet, schedule, horizon, action_dim, eta, guidance_weight, device="cpu", use_cuda_graph=False):
        super().__init__(None, schedule, horizon, action_dim, eta)
        self._device = torch.device(device)
        self._unet = unet.to(self._device)
        self._guidance_weight = guidance_weight
        self._use_cuda_graph = use_cuda_graph
        self._guided_graph = None
        self._unguided_graph = None

    @property
    def batch_size(self):
        return 1

    @property
    def device(self):
        return self._device

    @property
    def use_cuda_graph(self):
        return self._use_cuda_graph

    def time_features(self, step_index):
        """step_index 의 timestep 사인 특징 [1, time_embed_dim] (호스트 fp32)."""
        return sinusoidal_time_features(self.timestep_batch(step_index, 1), self._unet.time_embed_dim)

    def guidance_scale(self, step_index):
        """step 의 flow 시간 τ, 상태 배율 s, 논문 가이던스 가중치 w."""
        alpha_cumprod, _ = self.schedule.alpha_cumprod_pair(step_index)
        signal_scale = float(alpha_cumprod.sqrt())
        noise_scale = float((1.0 - alpha_cumprod).sqrt())
        state_scale = signal_scale + noise_scale
        flow_time = signal_scale / state_scale
        inverse_r2 = (flow_time ** 2 + (1.0 - flow_time) ** 2) / (1.0 - flow_time) ** 2
        guidance_weight = min((1.0 - flow_time) / flow_time * inverse_r2, self._guidance_weight)
        return flow_time, state_scale, guidance_weight

    def unguided_epsilon_on_device(self, noisy_sample, time_features, global_cond):
        """장치 텐서로 가이던스 없는 ε̂ 계산 (CUDA Graph 캡처 대상)."""
        with torch.no_grad():
            return self._unet(noisy_sample, time_features, global_cond)

    def guided_epsilon_on_device(self, noisy_input, time_features, global_cond, prefix_actions, prefix_weights,
                                 alpha_cumprod, state_scale, correction_scale):
        """장치 텐서로 논문 가중치 보정 ε' 계산 (CUDA Graph 캡처 대상, correction_scale = (1−τ)·w)."""
        with torch.enable_grad():
            noisy_sample = noisy_input.detach().requires_grad_(True)

            # 끝점 추정 (clip 없음)
            epsilon = self._unet(noisy_sample, time_features, global_cond)
            clean_sample = (noisy_sample - (1.0 - alpha_cumprod).sqrt() * epsilon) / alpha_cumprod.sqrt()

            # 가중 오차를 x_t 로 역전파한 VJP 를 flow 상태 기준으로 변환
            weighted_error = (prefix_weights[:, None] * (prefix_actions - clean_sample[0])).detach()
            vjp_on_state, = torch.autograd.grad(clean_sample[0], noisy_sample, grad_outputs=weighted_error)
        flow_correction = state_scale * vjp_on_state

        # 보정된 끝점과 일치하는 ε'
        guided_clean = clean_sample.detach() + correction_scale * flow_correction
        return (noisy_sample.detach() - alpha_cumprod.sqrt() * guided_clean) / (1.0 - alpha_cumprod).sqrt()

    def unguided_epsilon(self, noisy_sample, step_index, global_cond):
        """가이던스 없는 ε̂ 을 CPU 로 반환 (CUDA Graph 사용 시 그래프 재생)."""
        device_inputs = (noisy_sample.to(self._device), self.time_features(step_index).to(self._device),
                         global_cond.to(self._device))
        if not self._use_cuda_graph:
            return self.unguided_epsilon_on_device(*device_inputs).cpu()
        if self._unguided_graph is None:
            self._unguided_graph = CudaGraphFunction(self.unguided_epsilon_on_device, device_inputs, "rtc_unguided")
        return self._unguided_graph(*device_inputs).cpu()

    def guided_epsilon(self, noisy_sample, step_index, global_cond, target):
        """논문 가중치로 x̂_0 를 보정한 ε' 을 CPU 로 반환 (step 별 스칼라도 장치 텐서로 전달)."""
        alpha_cumprod, _ = self.schedule.alpha_cumprod_pair(step_index)
        flow_time, state_scale, guidance_weight = self.guidance_scale(step_index)
        device_inputs = (noisy_sample.to(self._device), self.time_features(step_index).to(self._device),
                         global_cond.to(self._device), target.prefix_actions.to(self._device),
                         target.prefix_weights.to(self._device), alpha_cumprod.to(self._device),
                         torch.tensor(state_scale, device=self._device),
                         torch.tensor((1.0 - flow_time) * guidance_weight, device=self._device))
        if not self._use_cuda_graph:
            return self.guided_epsilon_on_device(*device_inputs).cpu()
        if self._guided_graph is None:
            self._guided_graph = CudaGraphFunction(self.guided_epsilon_on_device, device_inputs, "rtc_guided")
        return self._guided_graph(*device_inputs).cpu()

    def generate(self, global_cond, target, generator):
        noisy_sample = self.initial_noise(1, generator)

        # K step 역확산 (목표가 없으면 가이던스 없음)
        for step_index in range(self.schedule.num_inference_steps):
            if target is None:
                epsilon = self.unguided_epsilon(noisy_sample, step_index, global_cond)
            else:
                epsilon = self.guided_epsilon(noisy_sample, step_index, global_cond, target)
            noisy_sample, _ = self.schedule.step(noisy_sample, epsilon, step_index, self._eta, generator)
        return noisy_sample[0], {"denoiser_calls": self.schedule.num_inference_steps}
