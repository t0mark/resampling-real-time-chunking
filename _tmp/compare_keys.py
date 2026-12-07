import torch, dill
from rs_rtc.policies.diffusion_unet import DiffusionUnet1D
payload = torch.load("/workspace/rs_rtc/assets/robomimic/checkpoints/square_ph.ckpt", map_location="cpu", pickle_module=dill, weights_only=False)
dp = [k for k in payload["state_dicts"]["ema_model"] if k.startswith("model.")]
unet = DiffusionUnet1D(10, 16, 46, (256, 512, 1024), 256, 5, 8)
ours = list(unet.state_dict().keys())
print(len(dp), len(ours))
for k in dp:
    if ".0.0." in k or "down_modules.0.2" in k or "up_modules.0.2" in k or "diffusion_step" in k: print("DP ", k)
for k in ours:
    if "._0._0." in k or ".0.0." in k or "_down_modules.0.2" in k or "_up_modules.0.2" in k or "step_encoder" in k: print("OUR", k)
