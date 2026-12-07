#!/usr/bin/env bash
# 확정 구간만 본 실험: 2 task × 3 방법 × 5 지연 × 4 shard (50 ep) = 120 작업, NPU 0~19
cd /home/jairlab/hw/rs_rtc
for shard in 0 1 2 3; do
  sed -e "s/^episodes: 200/episodes: 50/" -e "s/^seed_start: 4300000/seed_start: $((4300000 + shard * 50))/" \
    configs/eval_async_robomimic.yaml > _tmp/robomimic/frozen_main/configs/shard$shard.yaml
  echo "metrics_subdir: ../../_tmp/robomimic/frozen_main/out/s$shard" >> _tmp/robomimic/frozen_main/configs/shard$shard.yaml
done
job=0
for task in tool_hang_ph square_ph; do
  for method in bid_n64_eta05_frozen rs_rtc_n64_frozen rs_rtc_kf_n64_frozen; do
    for delay in 0 1 2 4 7; do
      for shard in 0 1 2 3; do
        sudo -n docker exec -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin \
          -w /workspace/rs_rtc airlab_hw_rtc /opt/venv_robosuite12/bin/python3 scripts/eval_async.py \
          --config _tmp/robomimic/frozen_main/configs/shard$shard.yaml --task $task --methods $method \
          --delays $delay --device-index $((job % 20)) --cpu-threads 1 \
          > _tmp/robomimic/frozen_main/logs/${task}_${method}_d${delay}_s${shard}.log 2>&1 &
        job=$((job + 1))
      done
    done
  done
done
wait
