"""개선안 폐루프 평가: 변형 1개 × 지연 1개를 본 실험과 같은 seed 로 평가한다.

결과: _tmp/rs_diag/closed/{변형}_d{지연}.csv (eval_async 와 같은 형식)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_improve import ImprovedRsRtcSampler
from rs_rtc import RESULTS_DIR
from rs_rtc.evaluation import evaluate_combination
from rs_rtc.backends import NpuDenoiserRuntime
from rs_rtc.policies.pretrained import load_pretrained_policy
from rs_rtc.samplers.ddim import DdimSchedule
from rs_rtc.samplers.rs_rtc import RsRtcSampler
from rs_rtc.utils.logging import setup_logger

LOGGER = setup_logger("rs_rtc", "eval_closed_diag")

# 변형 이름 → (use_replacement, adaptive_tempering, kalman_move, kalman_scale)
VARIANT_SETTINGS = {
    "C_replace": (True, False, False, 1.0),
    "B_kalman3": (False, False, True, 3.0),
    "B_kalman10": (False, False, True, 10.0),
    "B_kalman30": (False, False, True, 30.0),
    "B_kalman100": (False, False, True, 100.0),
    "B_kalman300": (False, False, True, 300.0),
    "B_kalman1000": (False, False, True, 1000.0),
}


def main():
    parser = argparse.ArgumentParser(description="개선안 폐루프 평가")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--npu-device", type=int, required=True)
    arguments = parser.parse_args()
    torch.set_num_threads(4)

    # 정책, 스케줄, NPU 런타임
    policy = load_pretrained_policy()
    schedule = DdimSchedule(policy.config["num_train_timesteps"], policy.config["num_inference_steps"],
                            policy.config["clip_sample_range"])
    runtime = NpuDenoiserRuntime(RESULTS_DIR / "compiled" / "pusht_unet_b64.rbln", arguments.npu_device, 64)
    sampler_arguments = (runtime, schedule, policy.horizon, policy.unet.action_dim, policy.unet.time_embed_dim,
                         0.5, 1000.0, 0.5)

    # 변형별 샘플러
    if arguments.variant == "rs64":
        sampler = RsRtcSampler(*sampler_arguments, False)
    else:
        use_replacement, adaptive_tempering, kalman_move, kalman_scale = VARIANT_SETTINGS[arguments.variant]
        sampler = ImprovedRsRtcSampler(*sampler_arguments, use_replacement, adaptive_tempering, kalman_move,
                                       kalman_scale=kalman_scale)

    # 본 실험과 같은 seed 설정, 결과는 _tmp/rs_diag/closed/
    config = {"seed_start": 100000, "max_episode_steps": 300, "sampler_seed": 0,
              "metrics_subdir": "../../_tmp/rs_diag/closed"}
    evaluate_combination(arguments.variant, sampler, arguments.delay, policy, config, arguments.episodes)


if __name__ == "__main__":
    main()
