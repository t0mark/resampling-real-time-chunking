"""저자 BID (약한 모델 없음) 평가: 과제 1개 × 지연 1개 × 에피소드 shard → out/{task}/bid_author_d{d}_s{shard}.csv
환경 seed·지연·η 는 기존 결과 (bid_n64_eta05, rs_rtc_n64) 와 동일.
"""
import argparse, csv, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
MULTIMODAL_DIR = HERE.parent / "multimodal"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(MULTIMODAL_DIR))
import rs_rtc.backends as backends
from author_bid import AuthorBidSampler
from rs_rtc.envs.async_executor import AsyncChunkExecutor
from rs_rtc.samplers.ddim import DdimSchedule
from rs_rtc.utils.logging import setup_logger

LOGGER = setup_logger("rs_rtc", "bid_author_eval")
MULTIMODAL_TASKS = ("block_pushing", "kitchen", "transport_ph")
ROBOMIMIC_TASKS = ("square_ph", "tool_hang_ph")
# 과제별 기존 결과의 환경 seed 시작값
SEED_STARTS = {"pusht": 100000, "square_ph": 4300000, "tool_hang_ph": 4300000,
               "block_pushing": 4300000, "kitchen": 4300000, "transport_ph": 4300000}
ETA = 0.5
PARTICLES = 64


def load_policy_and_env(task):
    """과제별 정책·환경 (다중 모드 과제는 multimodal 컴파일 폴더 사용)."""
    if task in MULTIMODAL_TASKS:
        backends.COMPILED_DIR = MULTIMODAL_DIR / "compiled"
        from envs import build_multimodal_environment
        from policy_loader import load_dp_lowdim_policy
        policy = load_dp_lowdim_policy(task, 10)
        return policy, build_multimodal_environment(policy)
    if task in ROBOMIMIC_TASKS:
        from rs_rtc.envs.robomimic_env import RobomimicEnvironment
        from rs_rtc.policies.pretrained_robomimic import load_robomimic_policy
        policy = load_robomimic_policy(task, 10)
        return policy, RobomimicEnvironment(policy.config, policy.config["max_episode_steps"])
    from rs_rtc.envs.pusht import PushTEnvironment
    from rs_rtc.policies.pretrained import load_pretrained_policy
    policy = load_pretrained_policy()
    return policy, PushTEnvironment(policy.n_obs_steps, 300)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True); parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--shard", type=int, default=0); parser.add_argument("--shard-size", type=int, default=50)
    parser.add_argument("--device", type=int, required=True)
    a = parser.parse_args(); torch.set_num_threads(1)

    policy, env = load_policy_and_env(a.task)
    schedule = DdimSchedule(policy.config["num_train_timesteps"], policy.config["num_inference_steps"],
                            policy.config["clip_sample_range"])
    denoiser = backends.build_denoiser("npu", policy.unet, policy.name, PARTICLES, a.device)
    sampler = AuthorBidSampler(denoiser, schedule, policy.horizon, policy.unet.action_dim, policy.unet.time_embed_dim,
                               ETA, policy.action_normalizer, policy.n_obs_steps - 1, policy.n_action_steps)
    executor = AsyncChunkExecutor(env, policy, sampler, a.delay)
    generator = torch.Generator().manual_seed(0)

    seed_start = SEED_STARTS[a.task] + a.shard * a.shard_size
    rows = []
    for i in range(a.shard_size):
        result = executor.run_episode(seed_start + i, generator)
        if hasattr(env, "official_metrics"):
            result.update(env.official_metrics())
        rows.append({"task": a.task, "method": "bid_author", "delay": a.delay, **result})
        LOGGER.info("[%s bid_author d=%d s%d] %d/%d success=%s max_reward=%.3f steps=%d", a.task, a.delay, a.shard,
                    i + 1, a.shard_size, result["success"], result["max_reward"], result["steps"])

    out = HERE / "out" / a.task; out.mkdir(parents=True, exist_ok=True)
    with open(out / f"bid_author_d{a.delay}_s{a.shard}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
