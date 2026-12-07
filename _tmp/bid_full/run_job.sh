#!/usr/bin/env bash
# 작업 1개: task delay shard device (pusht 는 시스템 python, 나머지는 robosuite 1.2 venv)
cd "$(dirname "$0")/../.."
PY=/opt/venv_robosuite12/bin/python3; [ "$1" = pusht ] && PY=python3
mkdir -p _tmp/bid_full/logs
sudo -n docker exec -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin -w /workspace/rs_rtc airlab_hw_rtc \
  $PY _tmp/bid_full/run_eval.py --task $1 --delay $2 --shard $3 --shard-size ${SHARD_SIZE:-50} --device $4 > _tmp/bid_full/logs/$1_d$2_s$3.log 2>&1
