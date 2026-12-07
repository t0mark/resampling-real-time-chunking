"""진단 기록 환경 (검증 전 지표, 임시): RobomimicEnvironment 를 상속해 매 step 끝단 위치·단계 도달을 기록.

진단값: 단계별 첫 도달 step (-1 = 미도달), 최대 도달 단계, 끝단 RMS jerk·LDLJ, 최장 멈춤 step 수.
"""
import numpy as np

from rs_rtc.envs.robomimic_env import RobomimicEnvironment
from stages import STAGE_NAMES, build_stage_checker

# 멈춤 판정: 끝단 속도 기준 (m/s)
STALL_SPEED = 0.01


class DiagnosticRobomimicEnvironment(RobomimicEnvironment):
    def __init__(self, policy_config, max_episode_steps):
        super().__init__(policy_config, max_episode_steps)
        raw_env = self._env
        self._env_name = type(raw_env).__name__
        self._stage_names = STAGE_NAMES[self._env_name]
        self._stage_checker = build_stage_checker(self._env_name, raw_env)
        self._stage_first_steps = {}
        self._eef_positions = []
        self._control_period = 1.0 / raw_env.control_freq

    @property
    def raw_env(self):
        return self._env

    def eef_position(self):
        """끝단 위치 (시뮬레이터 상태 직접 읽기, 부작용 없음)."""
        return np.array(self._env.sim.data.site_xpos[self._env.robots[0].eef_site_id], dtype=np.float64)

    def reset(self, seed):
        super().reset(seed)
        self._stage_checker.reset()
        self._stage_first_steps = {}
        self._eef_positions = [self.eef_position()]

    def step(self, policy_action):
        step_before = self.step_count
        super().step(policy_action)
        if self.step_count == step_before:
            return
        self._eef_positions.append(self.eef_position())
        for stage_name, is_reached in self._stage_checker.check().items():
            if is_reached and stage_name not in self._stage_first_steps:
                self._stage_first_steps[stage_name] = self.step_count

    def episode_diagnostics(self):
        diagnostics = {f"stage_{name}_step": self._stage_first_steps.get(name, -1) for name in self._stage_names}
        reached = [index + 1 for index, name in enumerate(self._stage_names) if name in self._stage_first_steps]
        diagnostics["furthest_stage"] = max(reached, default=0)
        diagnostics["sim_unstable"] = int(self.is_sim_unstable)
        positions = np.asarray(self._eef_positions)
        if len(positions) < 5:
            return {**diagnostics, "eef_rms_jerk": float("nan"), "eef_ldlj": float("nan"), "eef_max_stall_steps": 0}
        speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) / self._control_period
        squared_jerk = np.sum((np.diff(positions, n=3, axis=0) / self._control_period ** 3) ** 2, axis=1)
        diagnostics["eef_rms_jerk"] = round(float(np.sqrt(squared_jerk.mean())), 4)
        duration = len(speeds) * self._control_period
        jerk_integral = float(squared_jerk.sum()) * self._control_period
        peak_speed = float(speeds.max())
        diagnostics["eef_ldlj"] = (round(-float(np.log(duration ** 3 / peak_speed ** 2 * jerk_integral)), 4)
                                   if peak_speed > 0 and jerk_integral > 0 else float("nan"))
        longest = current = 0
        for speed in speeds:
            current = current + 1 if speed < STALL_SPEED else 0
            longest = max(longest, current)
        diagnostics["eef_max_stall_steps"] = longest
        return diagnostics
