"""다중 모드 과제 평가 (임시): 과제 1개 × 방법 1개 × 지연 1개 × 에피소드 shard → out/{label}/{task}/{method}_d{d}_s{shard}.csv

실행 (rs_rtc/ 에서): PYTHONPATH=src:. python _tmp/multimodal/run_eval.py --task kitchen --method rs_rtc_n64 --delay 1 --device 0
"""
import argparse, csv, sys
from pathlib import Path
import torch, yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from envs import build_multimodal_environment
from policy_loader import load_dp_lowdim_policy
from rs_rtc.ddim import DdimSchedule

from experiments.executor import AsyncChunkExecutor
from experiments.factory import build_sampler
from experiments.utils.logging import setup_logger

LOGGER = setup_logger("rs_rtc", "multimodal_eval")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True); parser.add_argument("--method", required=True)
    parser.add_argument("--delay", type=int, required=True); parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shard-size", type=int, default=50); parser.add_argument("--seed-start", type=int, default=None)
    parser.add_argument("--inference-steps", type=int, default=None); parser.add_argument("--label", default="main")
    parser.add_argument("--device", type=int, required=True)
    a = parser.parse_args(); torch.set_num_threads(1)
    config = yaml.safe_load(open(HERE / "methods.yaml"))
    method_config = config["methods"][a.method]
    policy = load_dp_lowdim_policy(a.task, a.inference_steps or config["num_inference_steps"])
    schedule = DdimSchedule(policy.config["num_train_timesteps"], policy.config["num_inference_steps"], policy.config["clip_sample_range"])
    sampler = build_sampler(method_config, policy, schedule, "cuda", a.device)
    env = build_multimodal_environment(policy)
    executor = AsyncChunkExecutor(env, policy, sampler, a.delay, frozen_only=method_config.get("frozen_only", False))
    generator = torch.Generator().manual_seed(0)
    seed_start = (a.seed_start if a.seed_start is not None else config["seed_start"]) + a.shard * a.shard_size
    rows = []
    for i in range(a.shard_size):
        result = executor.run_episode(seed_start + i, generator)
        result.update(env.official_metrics())
        rows.append({"task": a.task, "method": a.method, "delay": a.delay, **result})
        LOGGER.info("[%s %s d=%d s%d] %d/%d score=%.3f steps=%d", a.task, a.method, a.delay, a.shard, i + 1, a.shard_size,
                    result["mean_score"], result["steps"])
    out = HERE / "out" / a.label / a.task; out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{a.method}_d{a.delay}_s{a.shard}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
