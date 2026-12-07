"""진단 기록 평가 (임시): 방법 1개 × 지연 1개 × 에피소드 shard 를 진단 환경으로 실행해 CSV 저장.

결과: _tmp/robomimic/metric_check/out/{label}/{task}/{method}_d{d}_s{shard}.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_env import DiagnosticRobomimicEnvironment
from perturb_env import PerturbedEnvironment
from rs_rtc.envs.async_executor import AsyncChunkExecutor
from rs_rtc.evaluation import load_task_policy
from rs_rtc.samplers.ddim import DdimSchedule
from rs_rtc.samplers.factory import build_sampler
from rs_rtc.utils.logging import setup_logger

LOGGER = setup_logger("rs_rtc", "metric_check")
OUT_ROOT = Path(__file__).resolve().parent / "out"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shard-size", type=int, default=20)
    parser.add_argument("--sampler-seed", type=int, default=0)
    parser.add_argument("--label", default="base")
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--perturbation", choices=["none", "boundary_jump", "gripper_delay"], default="none")
    arguments = parser.parse_args()
    torch.set_num_threads(1)

    config = yaml.safe_load(open("configs/eval_async_robomimic.yaml"))
    config["task"] = arguments.task
    method_config = config["methods"][arguments.method]
    policy = load_task_policy(config)
    schedule = DdimSchedule(policy.config["num_train_timesteps"], policy.config["num_inference_steps"],
                            policy.config["clip_sample_range"])
    sampler = build_sampler(method_config, policy, schedule, "npu", arguments.device)
    if arguments.perturbation == "none":
        environment = DiagnosticRobomimicEnvironment(policy.config, policy.config["max_episode_steps"])
    else:
        environment = PerturbedEnvironment(policy.config, policy.config["max_episode_steps"], arguments.perturbation,
                                           arguments.delay, policy.n_action_steps)
    executor = AsyncChunkExecutor(environment, policy, sampler, arguments.delay,
                                  frozen_only=method_config.get("frozen_only", False))
    generator = torch.Generator().manual_seed(arguments.sampler_seed)

    rows = []
    seed_start = config["seed_start"] + arguments.shard * arguments.shard_size
    for episode_index in range(arguments.shard_size):
        result = executor.run_episode(seed_start + episode_index, generator)
        result.update(environment.episode_diagnostics())
        rows.append({"method": arguments.method, "delay": arguments.delay, **result})
        LOGGER.info("[%s %s d=%d s%d] %d/%d 성공=%d 최대단계=%d", arguments.task, arguments.method, arguments.delay,
                    arguments.shard, episode_index + 1, arguments.shard_size, result["success"], result["furthest_stage"])

    out_dir = OUT_ROOT / arguments.label / arguments.task
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{arguments.method}_d{arguments.delay}_s{arguments.shard}.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
