#!/usr/bin/env bash
# Tool Hang 운반 구간 분석용 궤적: 3 방법 × 10 shard (200 ep), d=4 → traces2/
cd /home/jairlab/hw/rs_rtc
job=0
for method in naive_async bid_n64_eta05 rs_rtc_n64; do
  for shard in $(seq 0 9); do
    sudo -n docker exec -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin \
      -w /workspace/rs_rtc airlab_hw_rtc /opt/venv_robosuite12/bin/python3 _tmp/robomimic/metric_check/run_trace.py \
      --task tool_hang_ph --method $method --shard $shard --out-name traces2 --device $((job % 20)) \
      > _tmp/robomimic/metric_check/logs/trace2_${method}_s${shard}.log 2>&1 &
    job=$((job + 1))
  done
done
wait
