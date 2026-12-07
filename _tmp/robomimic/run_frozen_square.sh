#!/usr/bin/env bash
# square 재실행: 3 방법 × 5 지연 × 4 shard = 60 작업 (결과 폴더를 task 별로 분리)
cd /home/jairlab/hw/rs_rtc
for shard in 0 1 2 3; do
  sed -e "s#frozen_main/out/s$shard#frozen_main/out_square_ph/s$shard#" _tmp/robomimic/frozen_main/configs/shard$shard.yaml \
    > _tmp/robomimic/frozen_main/configs/square_shard$shard.yaml
done
job=0
for method in bid_n64_eta05_frozen rs_rtc_n64_frozen rs_rtc_kf_n64_frozen; do
  for delay in 0 1 2 4 7; do
    for shard in 0 1 2 3; do
      sudo -n docker exec -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin \
        -w /workspace/rs_rtc airlab_hw_rtc /opt/venv_robosuite12/bin/python3 scripts/eval_async.py \
        --config _tmp/robomimic/frozen_main/configs/square_shard$shard.yaml --task square_ph --methods $method \
        --delays $delay --device-index $((job % 20)) --cpu-threads 1 \
        > _tmp/robomimic/frozen_main/logs/square_ph_${method}_d${delay}_s${shard}.log 2>&1 &
      job=$((job + 1))
    done
  done
done
wait
