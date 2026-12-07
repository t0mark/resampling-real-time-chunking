import mujoco, numpy as np, robosuite
env = robosuite.make("NutAssemblySquare", robots="Panda", has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
env.reset(); env.step(np.zeros(env.action_dim))
spec_ok = hasattr(mujoco, "MjSpec")
print("RESULT", mujoco.__version__, "robosuite ok, MjSpec", spec_ok)
