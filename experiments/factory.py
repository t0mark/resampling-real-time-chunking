"""방법 설정 → chunk 샘플러 생성 (type: vanilla | bid | rtc_paper | rs_rtc, 실행 장치 cuda | cpu)."""
from rs_rtc.ddim import DdimChunkSampler
from rs_rtc.sampler import RsRtcSampler

from experiments.baselines.bid import BidSampler
from experiments.baselines.rtc import RtcPaperSampler
from experiments.denoiser import build_denoiser, torch_device_name


def build_sampler(method_config, policy, schedule, backend, device_index=0):
    """방법 설정과 backend 로 chunk 샘플러를 만든다."""
    sampler_arguments = (schedule, policy.horizon, policy.unet.action_dim)
    method_type = method_config["type"]

    # CUDA Graph 는 cuda backend 에서만 사용
    use_cuda_graph = method_config.get("cuda_graph", False) and backend == "cuda"

    # 역전파 가이던스 (RTC): UNet 을 직접 받아 autograd 로 계산
    if method_type == "rtc_paper":
        return RtcPaperSampler(policy.unet, *sampler_arguments, method_config["eta"], method_config["guidance_weight"],
                               torch_device_name(backend, device_index), use_cuda_graph)

    # 순전파만 쓰는 방법: 고정 batch 노이즈 예측기
    denoiser = build_denoiser(backend, policy.unet, method_config["particles"], device_index, use_cuda_graph)
    if method_type == "rs_rtc":
        return RsRtcSampler(denoiser, *sampler_arguments, method_config["eta"], method_config["guidance_weight"],
                            method_config["ess_threshold"])
    if method_type == "bid":
        return BidSampler(denoiser, *sampler_arguments, method_config["eta"], policy.action_normalizer,
                          policy.n_obs_steps - 1, policy.n_action_steps, method_config.get("beta", 0.5),
                          method_config.get("num_mode", 3))
    if method_type == "vanilla":
        return DdimChunkSampler(denoiser, *sampler_arguments, method_config["eta"])
    raise ValueError(f"알 수 없는 방법 type: {method_type}")
