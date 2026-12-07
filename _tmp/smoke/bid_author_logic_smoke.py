"""BID (저자 로직) factory 생성 + PushT 짧은 에피소드 1개 실행 확인."""
import sys
import torch

sys.path.insert(0, "src")
from rs_rtc.policies.pretrained import load_pretrained_policy
from rs_rtc.samplers.ddim import DdimSchedule
from rs_rtc.samplers.factory import build_sampler
from rs_rtc.envs.pusht import PushTEnvironment
from rs_rtc.envs.async_executor import AsyncChunkExecutor

policy = load_pretrained_policy()
schedule = DdimSchedule(policy.config["num_train_timesteps"], policy.config["num_inference_steps"],
                        policy.config["clip_sample_range"])
sampler = build_sampler({"type": "bid", "particles": 8, "eta": 0.5}, policy, schedule, "cpu")
print(type(sampler).__name__, sampler.beta, sampler.num_mode, flush=True)
environment = PushTEnvironment(policy.n_obs_steps, 40)
result = AsyncChunkExecutor(environment, policy, sampler, 2).run_episode(100000, torch.Generator().manual_seed(0))
print({key: result[key] for key in list(result)[:10]}, flush=True)
