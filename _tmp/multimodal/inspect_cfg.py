import sys, torch, dill
from omegaconf import OmegaConf
for t in ["block_pushing", "kitchen", "transport_ph"]:
    payload = torch.load(f"/workspace/rs_rtc/_tmp/multimodal/assets/checkpoints/{t}.ckpt", map_location="cpu", pickle_module=dill, weights_only=False)
    c = payload["cfg"]
    print(f"== {t}: horizon {c.horizon} n_obs {c.n_obs_steps} n_action {c.n_action_steps} obs_dim {c.obs_dim} action_dim {c.action_dim} "
          f"obs_as_global {c.policy.get('obs_as_global_cond')} inference_steps {c.policy.num_inference_steps} train_steps {c.policy.noise_scheduler.num_train_timesteps} "
          f"down_dims {list(c.policy.model.down_dims)} oa_step {c.policy.get('oa_step_convention')}")
    print("   runner:", OmegaConf.to_container(c.task.env_runner))
    print("   normalizer keys:", [k for k in payload["state_dicts"]["ema_model"] if k.startswith("normalizer") and k.endswith("scale")])
