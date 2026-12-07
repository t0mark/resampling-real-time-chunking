#!/usr/bin/env bash
# robomimic 본 실험: 2 task × 4 방법 × 5 지연 = 40 작업, NPU 0~19 에 2 개씩 (공식 robosuite 1.2 venv)
cd /home/jairlab/hw/rs_rtc
job_index=0
for task in square_ph tool_hang_ph; do
  for method in naive_async bid_n64_eta05 rs_rtc_n64 rs_rtc_kf_n64; do
    for delay in 0 1 2 4 7; do
      device=$((job_index % 20))
      sudo -n docker exec -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin -w /workspace/rs_rtc airlab_hw_rtc \
        /opt/venv_robosuite12/bin/python3 scripts/eval_async.py --config configs/eval_async_robomimic.yaml \
        --task $task --methods $method --delays $delay --device-index $device --cpu-threads 2 \
        > _tmp/robomimic/main_logs/${task}_${method}_d${delay}.log 2>&1 &
      job_index=$((job_index + 1))
    done
  done
done
wait
echo "모든 작업 종료"
