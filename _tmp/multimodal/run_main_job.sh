#!/usr/bin/env bash
# 작업 1개: task method delay shard device
cd /home/jairlab/hw/rs_rtc
sudo -n docker exec -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin -w /workspace/rs_rtc airlab_hw_rtc \
  /opt/venv_robosuite12/bin/python3 _tmp/multimodal/run_eval.py --task $1 --method $2 --delay $3 --shard $4 --shard-size 50 \
  --label main --device $5 > _tmp/multimodal/logs/main_$1_$2_d$3_s$4.log 2>&1
