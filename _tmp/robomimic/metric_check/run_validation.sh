#!/usr/bin/env bash
# 2~4 단계 검증: d=4, 200 ep (10 shard × 20), 140 작업
#   base   : naive / BID / RS-RTC (sampler seed 0)          → 4단계 관련성
#   reseed : naive / RS-RTC (sampler seed 1)                → 2단계 재현성 (base 와 비교)
#   jump / gripper : naive + 일부러 망가뜨림                → 3단계 민감도 (base naive 와 비교)
cd /home/jairlab/hw/rs_rtc
job=0
launch() {  # task method label sampler_seed perturbation shard
  sudo -n docker exec -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin \
    -w /workspace/rs_rtc airlab_hw_rtc /opt/venv_robosuite12/bin/python3 _tmp/robomimic/metric_check/run_diag.py \
    --task $1 --method $2 --delay 4 --label $3 --sampler-seed $4 --perturbation $5 --shard $6 --device $((job % 20)) \
    > _tmp/robomimic/metric_check/logs/$3_$1_$2_s$6.log 2>&1 &
  job=$((job + 1))
}
mkdir -p _tmp/robomimic/metric_check/logs
for task in tool_hang_ph square_ph; do
  for shard in $(seq 0 9); do
    for method in naive_async bid_n64_eta05 rs_rtc_n64; do launch $task $method base 0 none $shard; done
    for method in naive_async rs_rtc_n64; do launch $task $method reseed 1 none $shard; done
    launch $task naive_async jump 0 boundary_jump $shard
    launch $task naive_async gripper 0 gripper_delay $shard
  done
done
wait
