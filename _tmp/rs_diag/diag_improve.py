"""개선안 개루프 진단: A 적응형 tempering, B Ensemble Kalman move, C 확정 구간 치환, A+B.

diag_openloop.py 와 같은 방식 (rs64 폐루프 주행, chunk 마다 같은 관측·목표·seed 로 모든 변형 생성).
출력: _tmp/rs_diag/out_improve/chunks_d{d}_s{shard}.csv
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_openloop import CountingDenoiser
from rs_rtc import RESULTS_DIR
from rs_rtc.envs.async_executor import AsyncChunkExecutor
from rs_rtc.envs.pusht import PushTEnvironment
from rs_rtc.backends import NpuDenoiserRuntime
from rs_rtc.policies.pretrained import load_pretrained_policy
from rs_rtc.samplers.base import weighted_inpainting_cost
from rs_rtc.samplers.bid import BidSampler
from rs_rtc.samplers.ddim import DdimSchedule
from rs_rtc.samplers.rs_rtc import RsRtcSampler, systematic_resample

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
LOGGER = logging.getLogger("rs_diag")
OUT_DIR = Path(__file__).resolve().parent / "out_improve"


class ImprovedRsRtcSampler(RsRtcSampler):
    """RS-RTC + (A) 적응형 tempering, (B) Ensemble Kalman move, (C) 확정 구간 치환."""

    def __init__(self, denoiser, schedule, horizon, action_dim, time_embed_dim, eta, guidance_strength,
                 ess_threshold, use_replacement, adaptive_tempering, kalman_move, ess_target=0.5, lambda_cap=10000.0, kalman_scale=1.0):
        super().__init__(denoiser, schedule, horizon, action_dim, time_embed_dim, eta, guidance_strength,
                         ess_threshold, use_replacement)
        self._adaptive_tempering = adaptive_tempering
        self._kalman_move = kalman_move
        self._ess_target = ess_target
        self._lambda_cap = lambda_cap
        self._kalman_scale = kalman_scale

    def effective_sample_size(self, log_weights):
        """정규화 가중치의 ESS."""
        normalized_weights = torch.softmax(log_weights, dim=0)
        return float(1.0 / (normalized_weights ** 2).sum())

    def solve_tempering(self, log_weights, previous_potential, costs, lambda_floor):
        """ESS 가 목표가 되는 λ 를 [λ_floor, λ_cap] 에서 이분 탐색."""
        target_ess = self._ess_target * self.batch_size
        if self.effective_sample_size(log_weights - lambda_floor * costs - previous_potential) <= target_ess:
            return lambda_floor
        if self.effective_sample_size(log_weights - self._lambda_cap * costs - previous_potential) >= target_ess:
            return self._lambda_cap
        lower, upper = lambda_floor, self._lambda_cap
        for _ in range(30):
            middle = 0.5 * (lower + upper)
            if self.effective_sample_size(log_weights - middle * costs - previous_potential) > target_ess:
                lower = middle
            else:
                upper = middle
        return lower

    def kalman_move(self, clean_sample, target, lambda_value):
        """입자 공분산으로 x̂_0 를 목표 쪽으로 이동 (EnKF 평균 이동, 관측 = √W 가중 확정·감쇠 구간)."""
        particle_count = clean_sample.shape[0]
        observed_mask = target.prefix_weights > 0
        observation_scale = target.prefix_weights[observed_mask].sqrt().unsqueeze(-1)

        # 상태 X [N, H·Da], 관측 h(X) [N, m], 목표 y [m]
        state = clean_sample.reshape(particle_count, -1)
        observation = (clean_sample[:, observed_mask] * observation_scale).reshape(particle_count, -1)
        observation_target = (target.prefix_actions[observed_mask] * observation_scale).reshape(-1)

        # 공분산과 칼만 이득 (likelihood exp(−λ c) ↔ 관측 잡음 분산 ΣW / (2λ))
        state_anomaly = state - state.mean(0, keepdim=True)
        observation_anomaly = observation - observation.mean(0, keepdim=True)
        cross_covariance = state_anomaly.T @ observation_anomaly / (particle_count - 1)
        observation_covariance = observation_anomaly.T @ observation_anomaly / (particle_count - 1)
        noise_variance = float(target.prefix_weights.sum()) / (2.0 * lambda_value)
        innovation_covariance = observation_covariance + noise_variance * torch.eye(observation.shape[1])
        kalman_gain = torch.linalg.solve(innovation_covariance, cross_covariance.T).T

        # 평균 이동
        moved_state = state + (observation_target.unsqueeze(0) - observation) @ kalman_gain.T
        return moved_state.reshape(clean_sample.shape)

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
        lambda_value = 0.0

        for step_index in range(step_count):
            # 노이즈 예측, 끝점 추정, cost
            epsilon = self.denoiser(noisy_sample, self.time_features(step_index, particle_count), batch_cond)
            clean_sample = self.schedule.predict_clean_sample(noisy_sample, epsilon, step_index)
            costs = weighted_inpainting_cost(clean_sample, target)

            # λ_k: 선형 일정 또는 적응형 tempering (λ 는 감소하지 않음)
            lambda_floor = max(self.potential_scale(step_index), lambda_value)
            if self._adaptive_tempering and step_index < step_count - 1:
                lambda_value = self.solve_tempering(log_weights, previous_potential, costs, lambda_floor)
            else:
                lambda_value = lambda_floor
            current_potential = -lambda_value * costs

            # 증분 log-weight, ESS 확인 후 resampling
            log_weights = log_weights + current_potential - previous_potential
            previous_potential = current_potential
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

            # Kalman move (마지막 step 제외), 이동 후 potential 재계산
            if self._kalman_move and step_index < step_count - 1:
                clean_sample = self.kalman_move(clean_sample, target, max(lambda_value, 1.0) * self._kalman_scale)
                clean_sample = clean_sample.clamp(-self.schedule._clip_sample_range, self.schedule._clip_sample_range)
                previous_potential = -lambda_value * weighted_inpainting_cost(clean_sample, target)

            # 확정 구간 치환 후 DDIM 갱신
            if self._use_replacement:
                clean_sample[:, :target.frozen_count] = target.prefix_actions[:target.frozen_count]
            noisy_sample = self.schedule.step_from_clean(clean_sample, epsilon, step_index, self._eta, generator)

        # cost 가 가장 작은 particle 선택
        final_costs = weighted_inpainting_cost(noisy_sample, target)
        best_index = int(torch.argmin(final_costs))
        return noisy_sample[best_index], {"resample_count": resample_count, "min_ess": min(ess_history),
                                          "final_lambda": lambda_value}


def build_variants(policy, schedule, npu_device):
    """변형 이름 → (sampler, counting denoiser)."""
    sampler_arguments = (schedule, policy.horizon, policy.unet.action_dim, policy.unet.time_embed_dim)
    runtime64 = CountingDenoiser(NpuDenoiserRuntime(RESULTS_DIR / "compiled" / "pusht_unet_b64.rbln", npu_device, 64))
    common = (runtime64, *sampler_arguments, 0.5, 1000.0, 0.5)
    return {
        "rs64": (RsRtcSampler(*common, False), runtime64),
        "bid64": (BidSampler(runtime64, *sampler_arguments, 0.5), runtime64),
        "A_adapt": (ImprovedRsRtcSampler(*common, False, True, False), runtime64),
        "B_kalman": (ImprovedRsRtcSampler(*common, False, False, True), runtime64),
        "B_kalman10": (ImprovedRsRtcSampler(*common, False, False, True, kalman_scale=10.0), runtime64),
        "C_replace": (ImprovedRsRtcSampler(*common, True, False, False), runtime64),
        "AB": (ImprovedRsRtcSampler(*common, False, True, True), runtime64),
    }


class ImproveDiagnosticGenerator:
    """chunk 마다 모든 변형을 같은 seed 로 생성해 기록하고, 주행용 rs64 chunk 를 반환."""

    def __init__(self, variants, frozen_count, first_action_index):
        self._variants = variants
        self._frozen_count = frozen_count
        self._first_action_index = first_action_index
        self.rows = []
        self.episode_seed = None
        self.chunk_index = 0
        self.last_candidates = None

    def generate(self, global_cond, target, generator):
        # 첫 chunk 는 주행용 rs64 로만 생성
        if target is None:
            return self._variants["rs64"][0].generate(global_cond, target, generator)

        # 변형별 생성 (같은 seed)
        chunk_seed = self.episode_seed * 1000 + self.chunk_index
        self.chunk_index += 1
        driver_chunk = None
        for variant_name, (sampler, _) in self._variants.items():
            chunk, stats = sampler.generate(global_cond, target, torch.Generator().manual_seed(chunk_seed))
            if variant_name == "rs64":
                driver_chunk = chunk

            # 지표: 가중 cost, 실행 구간 오차, 경계 변화량 (정규화 공간), 내부 변화량
            executed_slice = slice(self._first_action_index, self._frozen_count)
            executed_cost = (float(((chunk[executed_slice] - target.prefix_actions[executed_slice]) ** 2).sum(-1).mean())
                             if self._frozen_count > self._first_action_index else float("nan"))
            boundary_jump = float((chunk[self._frozen_count] - target.prefix_actions[self._frozen_count - 1]).norm())
            interior_step = float((chunk[self._frozen_count + 1:] - chunk[self._frozen_count:-1]).norm(dim=-1).mean())
            self.rows.append({"env_seed": self.episode_seed, "chunk": self.chunk_index, "variant": variant_name,
                              "weighted_cost": float(weighted_inpainting_cost(chunk.unsqueeze(0), target)[0]),
                              "executed_cost": executed_cost, "boundary_jump": boundary_jump,
                              "interior_step": interior_step, "resample_count": stats.get("resample_count", 0),
                              "final_lambda": stats.get("final_lambda", float("nan"))})
        return driver_chunk, {}


def main():
    parser = argparse.ArgumentParser(description="개선안 개루프 진단")
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--episodes", type=int, nargs=2, required=True, help="에피소드 index 범위 [시작, 끝)")
    parser.add_argument("--npu-device", type=int, required=True)
    parser.add_argument("--shard", type=int, required=True)
    arguments = parser.parse_args()
    torch.set_num_threads(2)

    # 정책, 스케줄, 변형, 실행기
    policy = load_pretrained_policy()
    schedule = DdimSchedule(policy.config["num_train_timesteps"], policy.config["num_inference_steps"],
                            policy.config["clip_sample_range"])
    variants = build_variants(policy, schedule, arguments.npu_device)
    environment = PushTEnvironment(policy.n_obs_steps, 300)
    diagnostic = ImproveDiagnosticGenerator(variants, policy.n_obs_steps - 1 + arguments.delay, policy.n_obs_steps - 1)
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
