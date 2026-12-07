"""1단계 검증용 영상 (임시): 본 실험 naive d=4 와 같은 순서로 에피소드를 돌리고, 지정 seed 만 렌더.

영상 = agentview 카메라 + 오른쪽 패널 (step, 현재 단계 판정 on/off, 첫 도달 step).
결과: videos/{task}_seed{seed}_{성공|실패}.mp4, videos/{task}_auto_stages.csv (자동 판정 첫 도달 step)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import imageio
import numpy as np
import robosuite
import torch
import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_env import DiagnosticRobomimicEnvironment
from rs_rtc.envs.async_executor import AsyncChunkExecutor
from rs_rtc.evaluation import load_task_policy
from rs_rtc.samplers.ddim import DdimSchedule
from rs_rtc.samplers.factory import build_sampler

VIDEO_DIR = Path(__file__).resolve().parent / "videos"
FRAME_SIZE = 384
PANEL_WIDTH = 300


class RenderingEnvironment(DiagnosticRobomimicEnvironment):
    """오프스크린 렌더러를 켠 진단 환경 (render_enabled 일 때 매 step 프레임 저장)."""

    def __init__(self, policy_config, max_episode_steps):
        super().__init__(policy_config, max_episode_steps)
        self.render_enabled = False
        self.frames = []

    @staticmethod
    def create_env(dataset_path, abs_action):
        with h5py.File(dataset_path, "r") as dataset_file:
            env_args = json.loads(dataset_file["data"].attrs["env_args"])
        env_kwargs = env_args["env_kwargs"]
        env_kwargs.update(has_renderer=False, has_offscreen_renderer=True, ignore_done=True, use_object_obs=True,
                          use_camera_obs=False)
        env_kwargs["controller_configs"]["control_delta"] = not abs_action
        return robosuite.make(env_args["env_name"], **env_kwargs)

    def reset(self, seed):
        super().reset(seed)
        self.frames = []
        if self.render_enabled:
            self.capture_frame()

    def step(self, policy_action):
        super().step(policy_action)
        if self.render_enabled:
            self.capture_frame()

    def capture_frame(self):
        image = self._env.sim.render(width=FRAME_SIZE, height=FRAME_SIZE, camera_name="agentview")[::-1]
        canvas = Image.new("RGB", (FRAME_SIZE + PANEL_WIDTH, FRAME_SIZE), (20, 20, 20))
        canvas.paste(Image.fromarray(image), (0, 0))
        draw = ImageDraw.Draw(canvas)
        current = self._stage_checker.check()
        draw.text((FRAME_SIZE + 10, 10), f"step {self.step_count}", fill=(255, 255, 255))
        for row, name in enumerate(self._stage_names):
            first = self._stage_first_steps.get(name)
            color = (80, 220, 80) if current[name] else (160, 160, 160)
            draw.text((FRAME_SIZE + 10, 40 + row * 30), f"{'ON ' if current[name] else 'off'} {name}", fill=color)
            draw.text((FRAME_SIZE + 200, 40 + row * 30), f"first {first if first is not None else '-'}", fill=color)
        self.frames.append(np.asarray(canvas))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--device", type=int, default=0)
    arguments = parser.parse_args()
    torch.set_num_threads(2)

    config = yaml.safe_load(open("configs/eval_async_robomimic.yaml"))
    config["task"] = arguments.task
    policy = load_task_policy(config)
    schedule = DdimSchedule(policy.config["num_train_timesteps"], policy.config["num_inference_steps"],
                            policy.config["clip_sample_range"])
    sampler = build_sampler(config["methods"]["naive_async"], policy, schedule, "npu", arguments.device)
    environment = RenderingEnvironment(policy.config, policy.config["max_episode_steps"])
    executor = AsyncChunkExecutor(environment, policy, sampler, 4)
    generator = torch.Generator().manual_seed(config["sampler_seed"])
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    # 본 실험과 같은 순서로 실행 (sampler 난수 상태 일치), 지정 seed 만 렌더
    rows = []
    for env_seed in range(config["seed_start"], max(arguments.seeds) + 1):
        environment.render_enabled = env_seed in arguments.seeds
        result = executor.run_episode(env_seed, generator)
        if not environment.render_enabled:
            continue
        diagnostics = environment.episode_diagnostics()
        label = "성공" if result["success"] else "실패"
        video_path = VIDEO_DIR / f"{arguments.task}_seed{env_seed}_{label}.mp4"
        imageio.mimwrite(video_path, environment.frames, fps=20, quality=7)
        rows.append({"env_seed": env_seed, "success": result["success"], "steps": result["steps"], **diagnostics})
        print(f"저장: {video_path.name} ({len(environment.frames)} 프레임)", flush=True)

    with open(VIDEO_DIR / f"{arguments.task}_auto_stages.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
