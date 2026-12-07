#!/usr/bin/env bash
# 작업 1개 실행: 인자 = 파이썬 경로, 설정, task, 방법, 지연, 장치, 로그 이름
cd /home/jairlab/hw/rs_rtc
python_bin=$1; config=$2; task=$3; method=$4; delay=$5; device=$6; log=$7
task_arg=""; [[ $task != pusht ]] && task_arg="--task $task"
sudo -n docker exec -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin \
  -w /workspace/rs_rtc airlab_hw_rtc $python_bin scripts/eval_async.py --config $config $task_arg \
  --methods $method --delays $delay --device-index $device --cpu-threads 1 > _tmp/sweep_by_delay/logs/$log.log 2>&1
