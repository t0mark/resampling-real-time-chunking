"""원인 진단: 가중치를 확정 구간만 (미실행 감쇠 구간 0) 으로 바꿨을 때 성공률이 naive 수준으로 회복되는지.

에피소드 shard 단위 실행. 결과: _tmp/robomimic/diag_frozen/out/{variant}_d{d}_s{shard}.csv
"""
import argparse
import torch
import yaml

import rs_rtc.envs.async_executor as executor_module
from rs_rtc.evaluation import evaluate_combination, load_task_policy
from rs_rtc.samplers.ddim import DdimSchedule
from rs_rtc.samplers.factory import build_sampler
from rs_rtc.utils.logging import setup_logger

LOGGER = setup_logger("rs_rtc", "diag_frozen")
ORIGINAL_WEIGHTS = executor_module.build_prefix_weights


def frozen_only_weights(horizon, frozen_count, overlap_end_index):
    weights = ORIGINAL_WEIGHTS(horizon, frozen_count, overlap_end_index)
    weights[frozen_count:] = 0.0
    return weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--weights", choices=["soft", "frozen"], required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shard-size", type=int, default=20)
    parser.add_argument("--device", type=int, required=True)
    arguments = parser.parse_args()
    torch.set_num_threads(2)

    if arguments.weights == "frozen":
        executor_module.build_prefix_weights = frozen_only_weights

    config = yaml.safe_load(open("configs/eval_async_robomimic.yaml"))
    config["task"] = arguments.task
    config["seed_start"] = config["seed_start"] + arguments.shard * arguments.shard_size
    config["metrics_subdir"] = f"../../_tmp/robomimic/diag_frozen/out/s{arguments.shard}"
    policy = load_task_policy(config)
    schedule = DdimSchedule(policy.config["num_train_timesteps"], policy.config["num_inference_steps"],
                            policy.config["clip_sample_range"])
    sampler = build_sampler(config["methods"][arguments.method], policy, schedule, "npu", arguments.device)
    evaluate_combination(f"{arguments.method}_{arguments.weights}", sampler, arguments.delay, policy, config,
                         arguments.shard_size)


if __name__ == "__main__":
    main()
