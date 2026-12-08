"""노이즈 예측기(UNet) 실행 래퍼: torch 장치 (cuda 또는 cpu) 에서 실행하고 호스트 CPU 텐서 ε̂ 를 돌려준다.

rs_rtc 샘플러의 호출 방식 denoiser(x_t [B, H, Da], timesteps [B], global_cond [B, obs_dim]) 에 맞춰
timestep 을 사인 특징으로 바꿔 UNet 에 넣는다 (호스트 fp32 계산 후 장치로 전송).
"""
import logging

import torch

from experiments.policies.diffusion_unet import sinusoidal_time_features
from experiments.utils.cuda_graph import CudaGraphFunction

LOGGER = logging.getLogger("rs_rtc.denoiser")
BACKENDS = ("cuda", "cpu")


class TorchDenoiser:
    """UNet 을 torch 장치에서 고정 batch 로 실행 (cuda 면 CUDA Graph 재생 가능)."""

    def __init__(self, unet, device, batch_size, use_cuda_graph=False):
        self._device = torch.device(device)
        self._unet = unet.to(self._device)
        self._batch_size = batch_size
        self._use_cuda_graph = use_cuda_graph
        self._forward_graph = None
        LOGGER.info("노이즈 예측기: device=%s, batch=%s, CUDA Graph=%s", self._device, batch_size,
                    self._use_cuda_graph)

    @property
    def batch_size(self):
        """고정 batch."""
        return self._batch_size

    def forward_on_device(self, noisy_action, time_features, global_cond):
        """장치 텐서로 ε̂ 계산 (CUDA Graph 캡처 대상)."""
        with torch.no_grad():
            return self._unet(noisy_action, time_features, global_cond)

    def __call__(self, noisy_action, timesteps, global_cond):
        # 고정 batch 확인
        if noisy_action.shape[0] != self._batch_size:
            raise ValueError(f"입력 batch {noisy_action.shape[0]} ≠ 설정 batch {self._batch_size}")

        # timestep 사인 특징 계산 후 장치로 전송, 실행 (CUDA Graph 사용 시 그래프 재생), 결과를 호스트로 복사
        time_features = sinusoidal_time_features(timesteps, self._unet.time_embed_dim)
        device_inputs = (noisy_action.to(self._device), time_features.to(self._device), global_cond.to(self._device))
        if not self._use_cuda_graph:
            return self.forward_on_device(*device_inputs).cpu()
        if self._forward_graph is None:
            self._forward_graph = CudaGraphFunction(self.forward_on_device, device_inputs,
                                                    f"unet_b{self._batch_size}")
        return self._forward_graph(*device_inputs).cpu()


def torch_device_name(backend, device_index):
    """backend 와 장치 번호로 torch 장치 이름 (cuda:0, cpu)."""
    if backend not in BACKENDS:
        raise ValueError(f"알 수 없는 backend: {backend} (가능: {BACKENDS})")
    return f"cuda:{device_index}" if backend == "cuda" else "cpu"


def build_denoiser(backend, unet, batch_size, device_index=0, use_cuda_graph=False):
    """backend 에 맞는 고정 batch 노이즈 예측기 (CUDA Graph 는 cuda 일 때만)."""
    use_cuda_graph = use_cuda_graph and backend == "cuda"
    return TorchDenoiser(unet, torch_device_name(backend, device_index), batch_size, use_cuda_graph)
