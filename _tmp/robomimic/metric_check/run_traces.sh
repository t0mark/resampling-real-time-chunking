#!/usr/bin/env bash
# 궤적 기록: 2 task × 3 방법 × 3 shard (60 ep), d=4
cd /home/jairlab/hw/rs_rtc
mkdir -p _tmp/robomimic/metric_check/logs
job=0
for task in tool_hang_ph square_ph; do
  for method in naive_async bid_n64_eta05 rs_rtc_n64; do
    for shard in 0 1 2; do
      sudo -n docker exec -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin \
        -w /workspace/rs_rtc airlab_hw_rtc /opt/venv_robosuite12/bin/python3 _tmp/robomimic/metric_check/run_trace.py \
        --task $task --method $method --shard $shard --device $((job % 20)) \
        > _tmp/robomimic/metric_check/logs/trace_${task}_${method}_s${shard}.log 2>&1 &
      job=$((job + 1))
    done
  done
done
wait
