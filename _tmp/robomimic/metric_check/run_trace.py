"""궤적 기록 실행 (임시): 결과 traces/{task}/{method}/seed{seed}.npz + stage_names"""
import argparse, sys
from pathlib import Path
import numpy as np, torch, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace_env import TraceEnvironment
from rs_rtc.envs.async_executor import AsyncChunkExecutor
from rs_rtc.evaluation import load_task_policy
from rs_rtc.samplers.ddim import DdimSchedule
from rs_rtc.samplers.factory import build_sampler

OUT = Path(__file__).resolve().parent / "traces"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True); parser.add_argument("--method", required=True)
    parser.add_argument("--delay", type=int, default=4); parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shard-size", type=int, default=20); parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--out-name", default="traces")
    a = parser.parse_args(); torch.set_num_threads(1)
    config = yaml.safe_load(open("configs/eval_async_robomimic.yaml")); config["task"] = a.task
    policy = load_task_policy(config)
    schedule = DdimSchedule(policy.config["num_train_timesteps"], policy.config["num_inference_steps"], policy.config["clip_sample_range"])
    sampler = build_sampler(config["methods"][a.method], policy, schedule, "npu", a.device)
    env = TraceEnvironment(policy.config, policy.config["max_episode_steps"])
    executor = AsyncChunkExecutor(env, policy, sampler, a.delay)
    generator = torch.Generator().manual_seed(0)
    out = OUT.parent / a.out_name / a.task / a.method; out.mkdir(parents=True, exist_ok=True)
    for i in range(a.shard_size):
        seed = config["seed_start"] + a.shard * a.shard_size + i
        result = executor.run_episode(seed, generator)
        np.savez_compressed(out / f"seed{seed}.npz", success=result["success"], stage_names=np.array(env._stage_names), **env.trace_arrays())
        print(f"{a.task} {a.method} seed{seed} 성공={result['success']}", flush=True)

if __name__ == "__main__":
    main()
