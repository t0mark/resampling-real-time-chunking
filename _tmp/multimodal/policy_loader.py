"""DP low-dim 체크포인트 범용 로더 (임시): 소스의 robomimic 로더와 같은 방식, 과제별 선택 항목만 다름."""
import logging
from pathlib import Path

import dill
import torch

from experiments.policies.diffusion_unet import DiffusionUnet1D
from experiments.policies.pretrained_robomimic import (CHECKPOINT_UNET_PREFIX, CLIP_SAMPLE_RANGE, LinearNormalizer,
                                                       RobomimicDiffusionPolicy, convert_checkpoint_key)

LOGGER = logging.getLogger("rs_rtc.policies")
ASSET_DIR = Path(__file__).resolve().parent / "assets"


def load_dp_lowdim_policy(task_name, num_inference_steps=10):
    payload = torch.load(ASSET_DIR / "checkpoints" / f"{task_name}.ckpt", map_location="cpu", pickle_module=dill,
                         weights_only=False)
    cfg = payload["cfg"]
    runner = cfg.task.env_runner
    policy_config = {
        "name": task_name,
        "horizon": int(cfg.horizon),
        "n_obs_steps": int(cfg.n_obs_steps),
        "n_action_steps": int(cfg.n_action_steps),
        "num_train_timesteps": int(cfg.policy.noise_scheduler.num_train_timesteps),
        "num_inference_steps": num_inference_steps,
        "clip_sample_range": CLIP_SAMPLE_RANGE,
        "abs_action": bool(runner.get("abs_action", False)),
        "max_episode_steps": int(runner.max_steps),
        "obs_keys": list(runner.obs_keys) if "obs_keys" in runner else None,
        "dataset_file": str(ASSET_DIR / "datasets" / task_name / "low_dim_abs.hdf5"),
    }
    model_config = cfg.policy.model
    unet = DiffusionUnet1D(action_dim=int(model_config.input_dim), horizon=policy_config["horizon"],
                           obs_dim=int(model_config.global_cond_dim), down_dims=tuple(model_config.down_dims),
                           time_embed_dim=int(model_config.diffusion_step_embed_dim),
                           kernel_size=int(model_config.kernel_size), group_count=int(model_config.n_groups))
    ema = payload["state_dicts"]["ema_model"]
    unet.load_state_dict({convert_checkpoint_key(k): v for k, v in ema.items() if k.startswith(CHECKPOINT_UNET_PREFIX)},
                         strict=True)
    unet.eval()
    LOGGER.info("DP 정책 로드: %s %s", task_name, policy_config)
    return RobomimicDiffusionPolicy(unet, policy_config,
                                    LinearNormalizer(ema["normalizer.params_dict.obs.scale"], ema["normalizer.params_dict.obs.offset"]),
                                    LinearNormalizer(ema["normalizer.params_dict.action.scale"], ema["normalizer.params_dict.action.offset"]))
