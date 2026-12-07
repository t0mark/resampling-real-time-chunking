"""단계 판정 자동 점검용 궤적 기록 환경 (임시): 매 step 단계 판정, 끝단·물체 위치, 그리퍼 간격, 삽입 거리 기록."""
import numpy as np

from diag_env import DiagnosticRobomimicEnvironment

# 과제 → 기록할 물체 (이름: body id 를 구하는 키)
TRACKED_OBJECTS = {"NutAssemblySquare": ("nut",), "ToolHang": ("frame", "tool", "stand")}


class TraceEnvironment(DiagnosticRobomimicEnvironment):
    def __init__(self, policy_config, max_episode_steps):
        super().__init__(policy_config, max_episode_steps)
        raw = self._env
        if self._env_name == "NutAssemblySquare":
            self._object_body_ids = {"nut": raw.obj_body_id[raw.nuts[raw.nut_id].name]}
        else:
            self._object_body_ids = {name: raw.obj_body_id[name] for name in ("frame", "tool", "stand")}
        self.trace = None

    def gripper_opening(self):
        """손가락 관절 간격 (클수록 열림)."""
        robot = self._env.robots[0]
        finger_qpos = [self._env.sim.data.qpos[index] for index in robot._ref_gripper_joint_pos_indexes]
        return float(finger_qpos[0] - finger_qpos[1])

    def insertion_distance(self):
        """Tool Hang: 프레임 끝 ↔ 받침대 바닥 거리 (_check_frame_assembled 의 (2) 와 같은 양, 기준 0.05 m)."""
        raw = self._env
        base_position = raw.sim.data.geom_xpos[raw.obj_geom_id["stand_base"]]
        site_name = "frame_tip_site" if "frame_tip_site" in raw.obj_site_id else "frame_mount_site"
        return float(np.linalg.norm(raw.sim.data.site_xpos[raw.obj_site_id[site_name]] - base_position))

    def record_trace(self, gripper_command=float("nan")):
        flags = self._stage_checker.check()
        self.trace["gripper_command"].append(gripper_command)
        self.trace["stages"].append([flags[name] for name in self._stage_names])
        self.trace["eef"].append(self.eef_position())
        self.trace["gripper"].append(self.gripper_opening())
        for name, body_id in self._object_body_ids.items():
            self.trace[name].append(np.array(self._env.sim.data.body_xpos[body_id], dtype=np.float64))
        if self._env_name == "ToolHang":
            self.trace["insertion"].append(self.insertion_distance())
            self.trace["frame_quat"].append(np.array(self._env.sim.data.body_xquat[self._object_body_ids["frame"]], dtype=np.float64))

    def reset(self, seed):
        super().reset(seed)
        self.trace = {"stages": [], "eef": [], "gripper": [], "gripper_command": [], "insertion": [], "frame_quat": [],
                      **{name: [] for name in self._object_body_ids}}
        self.record_trace()

    def step(self, policy_action):
        step_before = self.step_count
        super().step(policy_action)
        if self.step_count != step_before:
            self.record_trace(float(policy_action[-1]))

    def trace_arrays(self):
        return {key: np.asarray(value) for key, value in self.trace.items() if len(value)}
