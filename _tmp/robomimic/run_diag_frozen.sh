#!/usr/bin/env bash
# tool_hang d=4: BID η0, RS-RTC 를 확정 구간만 가중치로, 200 ep 를 10 shard × 20 ep 로 분할 (20 작업, NPU 0~19)
cd /home/jairlab/hw/rs_rtc
job=0
for method in bid_n64 rs_rtc_n64; do
  for shard in $(seq 0 9); do
    sudo -n docker exec -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin \
      -w /workspace/rs_rtc airlab_hw_rtc /opt/venv_robosuite12/bin/python3 _tmp/robomimic/diag_frozen.py \
      --method $method --weights frozen --task tool_hang_ph --delay 4 --shard $shard --device $((job % 20)) \
      > _tmp/robomimic/diag_frozen/${method}_s${shard}.log 2>&1 &
    job=$((job + 1))
  done
done
wait
