"""개루프 진단: 같은 (관측, 목표, 초기 노이즈) 에서 BID / RS-RTC 변형을 모두 돌려 chunk 단위로 비교한다.

폐루프 주행은 rs64 (본 실험 RS-RTC) 가 담당하고, chunk 마다 모든 변형을 같은 seed 로 생성한다.
확인 항목
    1. resampling 0 회 chunk 에서 rs64 == bid64 (η 0.5) 인지
    2. resampling 이 일어나는 DDIM step 위치
    3. N = 16 에서 BID vs RS-RTC 격차
    4. λ 일정 / ESS 기준 상향 시 격차
출력: _tmp/rs_diag/out/chunks_d{d}_s{shard}.csv (chunk × 변형 1행)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import argparse
import csv
import logging
import sys
from pathlib import Path

import torch

import rs_rtc.samplers.rs_rtc as rs_rtc_module
from rs_rtc import RESULTS_DIR
from rs_rtc.envs.async_executor import AsyncChunkExecutor
from rs_rtc.envs.pusht import PushTEnvironment
from rs_rtc.backends import NpuDenoiserRuntime
from rs_rtc.policies.pretrained import load_pretrained_policy
from rs_rtc.samplers.base import weighted_inpainting_cost
from rs_rtc.samplers.bid import BidSampler
from rs_rtc.samplers.ddim import DdimSchedule
from rs_rtc.samplers.rs_rtc import RsRtcSampler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
LOGGER = logging.getLogger("rs_diag")
OUT_DIR = Path(__file__).resolve().parent / "out"


class CountingDenoiser:
    """호출 횟수를 세는 denoiser 래퍼 (resampling 시점 = 현재까지 호출 수 − 1 = step index)."""

    def __init__(self, denoiser):
        self._denoiser = denoiser
        self.call_count = 0

    @property
    def batch_size(self):
        return self._denoiser.batch_size

    def __call__(self, noisy_action, time_features, global_cond):
        self.call_count += 1
        return self._denoiser(noisy_action, time_features, global_cond)


class ConstantLambdaRsRtcSampler(RsRtcSampler):
    """λ_k = λ_max 로 고정한 RS-RTC."""

    def potential_scale(self, step_index):
        return self._guidance_strength


class ResampleStepRecorder:
    """systematic_resample 호출 시 현재 sampler denoiser 의 step index 를 기록."""

    def __init__(self):
        self.active_denoiser = None
        self.steps = []
        self._original = rs_rtc_module.systematic_resample

    def __call__(self, normalized_weights, generator):
        self.steps.append(self.active_denoiser.call_count - 1)
        return self._original(normalized_weights, generator)


def build_variants(policy, schedule, npu_device):
    """변형 이름 → (sampler, counting denoiser)."""
    sampler_arguments = (schedule, policy.horizon, policy.unet.action_dim, policy.unet.time_embed_dim)
    compiled_dir = RESULTS_DIR / "compiled"
    runtime64 = CountingDenoiser(NpuDenoiserRuntime(compiled_dir / "pusht_unet_b64.rbln", npu_device, 64))
    runtime16 = CountingDenoiser(NpuDenoiserRuntime(compiled_dir / "pusht_unet_b16.rbln", npu_device, 16))
    return {
        "rs64": (RsRtcSampler(runtime64, *sampler_arguments, 0.5, 1000.0, 0.5, False), runtime64),
        "bid64": (BidSampler(runtime64, *sampler_arguments, 0.5), runtime64),
        "rs64_const": (ConstantLambdaRsRtcSampler(runtime64, *sampler_arguments, 0.5, 1000.0, 0.5, False), runtime64),
        "rs64_ess08": (RsRtcSampler(runtime64, *sampler_arguments, 0.5, 1000.0, 0.8, False), runtime64),
        "rs64_l3000": (RsRtcSampler(runtime64, *sampler_arguments, 0.5, 3000.0, 0.5, False), runtime64),
        "rs16": (RsRtcSampler(runtime16, *sampler_arguments, 0.5, 1000.0, 0.5, False), runtime16),
        "bid16": (BidSampler(runtime16, *sampler_arguments, 0.5), runtime16),
    }


class DiagnosticGenerator:
    """chunk 마다 모든 변형을 같은 seed 로 생성해 기록하고, 주행용 rs64 chunk 를 반환."""

    def __init__(self, variants, recorder, frozen_count, first_action_index):
        self._variants = variants
        self._recorder = recorder
        self._frozen_count = frozen_count
        self._first_action_index = first_action_index
        self.rows = []
        self.episode_seed = None
        self.chunk_index = 0
        self.last_candidates = None

    def generate(self, global_cond, target, generator):
        # 첫 chunk 는 주행용 rs64 로만 생성
        driver_sampler = self._variants["rs64"][0]
        if target is None:
            return driver_sampler.generate(global_cond, target, generator)

        # 변형별 생성 (같은 seed)
        chunk_seed = self.episode_seed * 1000 + self.chunk_index
        self.chunk_index += 1
        outputs = {}
        for variant_name, (sampler, denoiser) in self._variants.items():
            denoiser.call_count = 0
            self._recorder.active_denoiser = denoiser
            self._recorder.steps = []
            variant_generator = torch.Generator().manual_seed(chunk_seed)
            chunk, stats = sampler.generate(global_cond, target, variant_generator)
            outputs[variant_name] = chunk

            # 지표: 가중 cost, 실행 구간 오차, resampling 횟수와 step
            weighted_cost = float(weighted_inpainting_cost(chunk.unsqueeze(0), target)[0])
            executed_slice = slice(self._first_action_index, self._frozen_count)
            executed_cost = (float(((chunk[executed_slice] - target.prefix_actions[executed_slice]) ** 2).sum(-1).mean())
                             if self._frozen_count > self._first_action_index else float("nan"))
            self.rows.append({"env_seed": self.episode_seed, "chunk": self.chunk_index, "variant": variant_name,
                              "weighted_cost": weighted_cost, "executed_cost": executed_cost,
                              "resample_count": stats.get("resample_count", 0),
                              "resample_steps": " ".join(str(step) for step in self._recorder.steps),
                              "min_ess": stats.get("min_ess", float("nan")),
                              "diff_vs_bid64": float("nan")})

        # rs64 와 bid64 출력 차이 (resampling 0 회면 0 이어야 함)
        difference = float((outputs["rs64"] - outputs["bid64"]).abs().max())
        for row in self.rows[-len(self._variants):]:
            if row["variant"] == "rs64":
                row["diff_vs_bid64"] = difference
        return outputs["rs64"], {"denoiser_calls": 0}


def main():
    parser = argparse.ArgumentParser(description="BID vs RS-RTC 개루프 진단")
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--episodes", type=int, nargs=2, required=True, help="에피소드 index 범위 [시작, 끝)")
    parser.add_argument("--npu-device", type=int, required=True)
    parser.add_argument("--shard", type=int, required=True)
    arguments = parser.parse_args()
    torch.set_num_threads(2)

    # resampling step 기록기 설치
    recorder = ResampleStepRecorder()
    rs_rtc_module.systematic_resample = recorder

    # 정책, 스케줄, 변형, 실행기
    policy = load_pretrained_policy()
    schedule = DdimSchedule(policy.config["num_train_timesteps"], policy.config["num_inference_steps"],
                            policy.config["clip_sample_range"])
    variants = build_variants(policy, schedule, arguments.npu_device)
    environment = PushTEnvironment(policy.n_obs_steps, 300)
    frozen_count = policy.n_obs_steps - 1 + arguments.delay
    diagnostic = DiagnosticGenerator(variants, recorder, frozen_count, policy.n_obs_steps - 1)
    executor = AsyncChunkExecutor(environment, policy, diagnostic, arguments.delay)
    driver_generator = torch.Generator().manual_seed(0)

    # 에피소드 반복
    for episode_index in range(*arguments.episodes):
        diagnostic.episode_seed = 100000 + episode_index
        diagnostic.chunk_index = 0
        result = executor.run_episode(diagnostic.episode_seed, driver_generator)
        LOGGER.info("d=%d 에피소드 %d 완료: 성공=%d, 누적 행 %d", arguments.delay, episode_index, result["success"],
                    len(diagnostic.rows))

    # 저장
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"chunks_d{arguments.delay}_s{arguments.shard}.csv"
    with open(out_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(diagnostic.rows[0].keys()))
        writer.writeheader()
        writer.writerows(diagnostic.rows)
    LOGGER.info("저장: %s", out_path)


if __name__ == "__main__":
    main()
