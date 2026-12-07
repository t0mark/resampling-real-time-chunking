#!/usr/bin/env bash
# 동기 재현: 3 과제 × (DDIM10 η0, 100 step η1) × 50 ep (5 shard × 10), d=0
cd /home/jairlab/hw/rs_rtc
job=0
for task in block_pushing kitchen transport_ph; do
  for shard in 0 1 2 3 4; do
    for cfg in "naive_async 10" "naive_s100_eta1 100"; do
      set -- $cfg
      sudo -n docker exec -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin -w /workspace/rs_rtc airlab_hw_rtc \
        /opt/venv_robosuite12/bin/python3 _tmp/multimodal/run_eval.py --task $task --method $1 --inference-steps $2 --delay 0 \
        --shard $shard --shard-size 10 --label repro --device $((job % 20)) > _tmp/multimodal/logs/repro_${task}_$1_s$shard.log 2>&1 &
      job=$((job + 1))
    done
  done
done
wait
