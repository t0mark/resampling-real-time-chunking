"""RS-RTC λ 스윕 (확정 구간만 가중치), 에피소드 shard 단위. 결과: _tmp/robomimic/diag_lambda/out/s{shard}/rs_rtc_frozen_l{λ}_d{d}.csv"""
import argparse
import torch
import yaml

from rs_rtc.evaluation import evaluate_combination, load_task_policy
from rs_rtc.samplers.ddim import DdimSchedule
from rs_rtc.samplers.factory import build_sampler
from rs_rtc.utils.logging import setup_logger

LOGGER = setup_logger("rs_rtc", "diag_lambda")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--guidance", type=float, required=True)
    parser.add_argument("--task", default="tool_hang_ph")
    parser.add_argument("--delay", type=int, default=4)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shard-size", type=int, default=20)
    parser.add_argument("--device", type=int, required=True)
    arguments = parser.parse_args()
    torch.set_num_threads(2)

    config = yaml.safe_load(open("configs/eval_async_robomimic.yaml"))
    config["task"] = arguments.task
    config["seed_start"] = config["seed_start"] + arguments.shard * arguments.shard_size
    config["metrics_subdir"] = f"../../_tmp/robomimic/diag_lambda/out/s{arguments.shard}"
    method_config = {**config["methods"]["rs_rtc_n64"], "guidance_strength": arguments.guidance, "frozen_only": True}
    policy = load_task_policy(config)
    schedule = DdimSchedule(policy.config["num_train_timesteps"], policy.config["num_inference_steps"],
                            policy.config["clip_sample_range"])
    sampler = build_sampler(method_config, policy, schedule, "npu", arguments.device)
    evaluate_combination(f"rs_rtc_frozen_l{int(arguments.guidance)}", sampler, arguments.delay, policy, config,
                         arguments.shard_size, frozen_only=True)


if __name__ == "__main__":
    main()
