"""다중 모드 과제 환경 래퍼 (임시): PushTEnvironment·RobomimicEnvironment 와 같은 인터페이스 + 공식 지표.

Block Pushing : DP BlockPushMultimodal + FlattenObservation, seed → reset (DP 평가와 동일)
                공식 지표 mean_score = 보상 고유값 합 (0, 0.49, 0.51), p1 (> 0.4), p2 (> 0.9)
Kitchen       : DP KitchenAllV0 (abs action, robot_noise_ratio 0.1) + KitchenLowdimWrapper, seed → reset
                공식 지표 mean_score = 보상 합 / 7, 완료 하위 과제 수
Transport     : RobomimicEnvironment 상속, 두 팔 행동 [20] → [14] 변환. 공식 지표 성공률
"""
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

DP_ROOT = Path(__file__).resolve().parent / "assets" / "diffusion_policy-main"
sys.path.insert(0, str(DP_ROOT))
os.environ.setdefault("MUJOCO_GL", "osmesa")


class GymLowdimEnvironment:
    """gym (0.21) 환경 공통: 관측 이력, step 수, 종료, 보상 기록."""

    def __init__(self, env, n_obs_steps, max_episode_steps):
        self._env = env
        self._n_obs_steps = n_obs_steps
        self._max_episode_steps = max_episode_steps
        self._obs_history = deque(maxlen=n_obs_steps)
        self._rewards = []
        self._last_info = {}
        self._step_count = 0
        self._is_done = False

    @property
    def step_count(self):
        return self._step_count

    @property
    def is_done(self):
        return self._is_done

    def reset(self, seed):
        self._env.seed(seed)
        observation = self._env.reset()
        self._rewards, self._last_info, self._step_count, self._is_done = [], {}, 0, False
        for _ in range(self._n_obs_steps):
            self._obs_history.append(np.asarray(observation, dtype=np.float32))

    def observation_history(self):
        return (torch.from_numpy(np.stack(self._obs_history)).unsqueeze(0),)

    def step(self, policy_action):
        observation, reward, done, info = self._env.step(np.asarray(policy_action, dtype=np.float64))
        self._obs_history.append(np.asarray(observation, dtype=np.float32))
        self._rewards.append(float(reward))
        self._last_info = info
        self._step_count += 1
        self._is_done = bool(done) or self._step_count >= self._max_episode_steps


class BlockPushEnvironment(GymLowdimEnvironment):
    def __init__(self, policy_config, max_episode_steps):
        from gym.wrappers import FlattenObservation
        from diffusion_policy.env.block_pushing.block_pushing_multimodal import BlockPushMultimodal
        env = FlattenObservation(BlockPushMultimodal(control_frequency=10, shared_memory=False, seed=0,
                                                     abs_action=policy_config["abs_action"]))
        super().__init__(env, policy_config["n_obs_steps"], max_episode_steps)

    def official_metrics(self):
        total_reward = float(np.unique(self._rewards).sum()) if self._rewards else 0.0
        return {"mean_score": round(total_reward, 4), "p1": int(total_reward > 0.4), "p2": int(total_reward > 0.9)}

    @property
    def max_reward(self):
        return self.official_metrics()["mean_score"]

    @property
    def is_success(self):
        return bool(self.official_metrics()["p2"])


class KitchenEnvironment(GymLowdimEnvironment):
    def __init__(self, policy_config, max_episode_steps):
        from diffusion_policy.env.kitchen.v0 import KitchenAllV0
        from diffusion_policy.env.kitchen.kitchen_lowdim_wrapper import KitchenLowdimWrapper
        kitchen = KitchenAllV0(use_abs_action=policy_config["abs_action"])
        kitchen.robot_noise_ratio = 0.1
        super().__init__(KitchenLowdimWrapper(env=kitchen, init_qpos=None, init_qvel=None),
                         policy_config["n_obs_steps"], max_episode_steps)

    def official_metrics(self):
        completed = len(self._last_info.get("completed_tasks", []))
        return {"mean_score": round(float(np.sum(self._rewards)) / 7, 4), "n_completed": completed,
                **{f"p{n}": int(completed >= n) for n in range(1, 8)}}

    @property
    def max_reward(self):
        return self.official_metrics()["mean_score"]

    @property
    def is_success(self):
        return self.official_metrics()["n_completed"] >= 4


def build_multimodal_environment(policy):
    """정책 이름에 맞는 환경."""
    max_steps = policy.config["max_episode_steps"]
    if policy.name == "block_pushing":
        return BlockPushEnvironment(policy.config, max_steps)
    if policy.name == "kitchen":
        return KitchenEnvironment(policy.config, max_steps)
    from transport_env import TransportEnvironment
    return TransportEnvironment(policy.config, max_steps)
