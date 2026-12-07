#!/usr/bin/env bash
# η 효과 분리: tool_hang × (naive η0.5, BID η0) × d {0, 4}, NPU 0~3
cd /home/jairlab/hw/rs_rtc
device=0
for method in naive_async_eta05 bid_n64; do
  for delay in 0 4; do
    sudo -n docker exec -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin \
      -w /workspace/rs_rtc airlab_hw_rtc /opt/venv_robosuite12/bin/python3 scripts/eval_async.py \
      --config configs/eval_async_robomimic.yaml --task tool_hang_ph --methods $method --delays $delay \
      --device-index $device --cpu-threads 2 > _tmp/robomimic/main_logs/tool_hang_ph_${method}_d${delay}.log 2>&1 &
    device=$((device + 1))
  done
done
wait
