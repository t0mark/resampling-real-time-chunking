"""robomimic 과제의 단계 판정: 시뮬레이터 상태로 하위 단계 통과 여부를 매 step 계산한다.

판정은 robosuite 공식 함수와 기준을 그대로 쓴다.
    Square (NutAssemblySquare): staged_rewards 의 잡기 판정, on_peg 의 xy 기준, _check_success
    Tool Hang (ToolHang): _check_grasp, _check_frame_assembled, _check_success
단계 이름은 과제 진행 순서다 (마지막 단계 = 공식 성공).
"""
import numpy as np

# 들기 판정: 시작 위치보다 너트가 올라간 높이 (m)
NUT_LIFT_HEIGHT = 0.05
# 기둥 위 정렬 판정: on_peg 의 xy 허용 오차 (m)
PEG_XY_TOLERANCE = 0.03

# 과제 이름 → 단계 이름 (진행 순서)
STAGE_NAMES = {
    "NutAssemblySquare": ("nut_grasped", "nut_lifted", "nut_over_peg", "success"),
    "ToolHang": ("frame_grasped", "frame_assembled", "tool_grasped", "success"),
}


class SquareStageChecker:
    """Square: 너트 잡기 → 들기 → 기둥 위 정렬 → 성공."""

    def __init__(self, env):
        self._env = env
        self._nut = env.nuts[env.nut_id]
        self._nut_body_id = env.obj_body_id[self._nut.name]
        self._peg_body_id = env.peg1_body_id if env.nut_id == 0 else env.peg2_body_id
        self._initial_nut_height = None

    def reset(self):
        """에피소드 시작 시 너트 높이 기록."""
        self._initial_nut_height = float(self._env.sim.data.body_xpos[self._nut_body_id][2])

    def check(self):
        """현재 step 의 단계 통과 여부 dict."""
        nut_position = self._env.sim.data.body_xpos[self._nut_body_id]
        peg_position = self._env.sim.data.body_xpos[self._peg_body_id]
        is_grasped = bool(self._env._check_grasp(gripper=self._env.robots[0].gripper,
                                                 object_geoms=self._nut.contact_geoms))
        return {
            "nut_grasped": is_grasped,
            "nut_lifted": is_grasped and float(nut_position[2]) > self._initial_nut_height + NUT_LIFT_HEIGHT,
            "nut_over_peg": bool(np.all(np.abs(nut_position[:2] - peg_position[:2]) < PEG_XY_TOLERANCE)),
            "success": bool(self._env._check_success()),
        }


class ToolHangStageChecker:
    """Tool Hang: 프레임 잡기 → 프레임 삽입 → 도구 잡기 → 성공."""

    def __init__(self, env):
        self._env = env

    def reset(self):
        """시작 상태 기록 없음."""

    def check(self):
        """현재 step 의 단계 통과 여부 dict."""
        gripper = self._env.robots[0].gripper
        return {
            "frame_grasped": bool(self._env._check_grasp(gripper=gripper, object_geoms=self._env.frame)),
            "frame_assembled": bool(self._env._check_frame_assembled()),
            "tool_grasped": bool(self._env._check_grasp(gripper=gripper, object_geoms=self._env.tool)),
            "success": bool(self._env._check_success()),
        }


def build_stage_checker(env_name, env):
    """과제 이름에 맞는 단계 판정기."""
    if env_name == "NutAssemblySquare":
        return SquareStageChecker(env)
    if env_name == "ToolHang":
        return ToolHangStageChecker(env)
    raise ValueError(f"단계 판정이 없는 과제: {env_name}")
