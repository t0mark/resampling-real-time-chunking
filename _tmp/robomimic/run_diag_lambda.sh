#!/usr/bin/env bash
# tool_hang d=4, RS-RTC 확정 구간만, λ ∈ {30, 100, 300} × 400 ep (20 shard × 20 ep) = 60 작업
cd /home/jairlab/hw/rs_rtc
job=0
for guidance in 30 100 300; do
  for shard in $(seq 0 19); do
    sudo -n docker exec -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin \
      -w /workspace/rs_rtc airlab_hw_rtc /opt/venv_robosuite12/bin/python3 _tmp/robomimic/diag_lambda.py \
      --guidance $guidance --shard $shard --device $((job % 20)) \
      > _tmp/robomimic/diag_lambda/l${guidance}_s${shard}.log 2>&1 &
    job=$((job + 1))
  done
done
wait
