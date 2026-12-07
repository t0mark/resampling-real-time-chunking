import sys, torch, dill
from omegaconf import OmegaConf
payload = torch.load(sys.argv[1], map_location="cpu", pickle_module=dill, weights_only=False)
print("payload keys", list(payload.keys()))
cfg = payload["cfg"]
print(OmegaConf.to_yaml({k: cfg[k] for k in ["horizon","n_obs_steps","n_action_steps","n_latency_steps","obs_as_global_cond","obs_dim","action_dim"] if k in cfg}))
print(OmegaConf.to_yaml(cfg.policy))
print("task:", OmegaConf.to_yaml(cfg.task))
sd = payload["state_dicts"]
print("state_dicts", list(sd.keys()))
ema = sd["ema_model"]
for k, v in ema.items():
    if not k.startswith("model.down_modules") and not k.startswith("model.up_modules"):
        print(k, tuple(v.shape))
