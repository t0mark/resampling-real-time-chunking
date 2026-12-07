"""3단계 민감도 검증용 일부러 망가뜨린 환경 (임시).

boundary_jump : chunk 전환 step 마다 목표 위치에 2 cm 랜덤 점프 1 step 주입 → 끝단 jerk 증가 예상
gripper_delay : 그리퍼 명령을 5 step 늦게 전달 → 잡기 단계 지연·실패 증가 예상
"""
from collections import deque

import numpy as np

from diag_env import DiagnosticRobomimicEnvironment

JUMP_SIZE = 0.02
GRIPPER_DELAY_STEPS = 5


class PerturbedEnvironment(DiagnosticRobomimicEnvironment):
    def __init__(self, policy_config, max_episode_steps, perturbation, delay_steps, execute_steps):
        super().__init__(policy_config, max_episode_steps)
        self._perturbation = perturbation
        self._delay_steps = delay_steps
        self._execute_steps = execute_steps
        self._rng = np.random.default_rng(0)
        self._gripper_history = deque()

    def reset(self, seed):
        super().reset(seed)
        self._rng = np.random.default_rng(seed)
        self._gripper_history = deque()

    def step(self, policy_action):
        action = np.array(policy_action, dtype=np.float64)
        step_index = self.step_count

        # chunk 전환 step (첫 chunk s 스텝 후, 매 cycle 의 d 번째 step) 에 위치 점프
        if self._perturbation == "boundary_jump":
            is_boundary = step_index >= self._execute_steps and (step_index - self._execute_steps - self._delay_steps) % self._execute_steps == 0
            if is_boundary:
                direction = self._rng.normal(size=3)
                action[:3] += JUMP_SIZE * direction / np.linalg.norm(direction)

        # 그리퍼 명령 지연
        if self._perturbation == "gripper_delay":
            self._gripper_history.append(action[-1])
            action[-1] = self._gripper_history[0] if len(self._gripper_history) > GRIPPER_DELAY_STEPS else -1.0
            if len(self._gripper_history) > GRIPPER_DELAY_STEPS:
                self._gripper_history.popleft()
        super().step(action)
