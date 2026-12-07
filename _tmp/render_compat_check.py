import os, sys
os.environ.setdefault("MUJOCO_GL", "osmesa")
sys.path.insert(0, "/workspace/rs_rtc/scripts/render")
import mujoco, numpy as np, yaml
from scene import PushTScene
cfg = yaml.safe_load(open("/workspace/rs_rtc/configs/render.yaml"))
rec = np.load("/workspace/rs_rtc/results/render/naive_async_d4_ep0.npz")
scene = PushTScene("/workspace/rs_rtc/assets/franka_emika_panda/panda.xml", cfg["mujoco"]["scene"] if "mujoco" in cfg else cfg["scene"], rec["goal_pose"], 320, 240)
r = mujoco.Renderer(scene.model, 240, 320)
r.update_scene(scene._data); img = r.render()
print("RESULT render ok", mujoco.__version__, img.shape, img.mean())
