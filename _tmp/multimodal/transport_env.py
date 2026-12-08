"""Transport (두 팔) 환경 (임시): RobomimicEnvironment 상속, 행동 [20] → [14] (팔마다 위치 3 + 회전 6D 6 + 그리퍼 1 → 축-각)."""
import numpy as np

from experiments.envs.robomimic import RobomimicEnvironment, policy_action_to_env_action


class TransportEnvironment(RobomimicEnvironment):
    def __init__(self, policy_config, max_episode_steps):
        super().__init__(policy_config, max_episode_steps)
        # 부모 step 의 한 팔 변환을 끄고 여기서 두 팔 변환 (제어기는 이미 절대 자세 모드)
        self._two_arm_abs_action = self._abs_action
        self._abs_action = False

    def step(self, policy_action):
        policy_action = np.asarray(policy_action, dtype=np.float64)
        if self._two_arm_abs_action:
            policy_action = np.concatenate([policy_action_to_env_action(policy_action[:10]),
                                            policy_action_to_env_action(policy_action[10:])])
        super().step(policy_action)

    def official_metrics(self):
        return {"mean_score": float(self.is_success)}
