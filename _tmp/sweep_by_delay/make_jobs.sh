#!/usr/bin/env bash
# 검증 스윕 작업 목록: shard 설정 생성 + jobs.txt (한 줄 = 파이썬 경로, 설정, task, 방법, 지연, 장치, 로그 이름)
cd /home/jairlab/hw/rs_rtc
OUT=_tmp/sweep_by_delay
METHODS="${METHODS:-naive_async rs_rtc_n64_frozen_l100 rs_rtc_n64_frozen_l1000 rs_rtc_n64}"
JOBS=${JOBS:-$OUT/jobs.txt}; rm -f $JOBS
for shard in 0 1 2 3; do
  sed -e "s/^episodes: 200/episodes: 50/" -e "s/^seed_start: 200000/seed_start: $((200000 + shard * 50))/" \
      -e "s#^metrics_subdir: .*#metrics_subdir: ../../$OUT/out/pusht/s$shard#" configs/sweep_by_delay_val.yaml > $OUT/configs/pusht_s$shard.yaml
  sed -e "s/^episodes: 200/episodes: 50/" -e "s/^seed_start: 4500000/seed_start: $((4500000 + shard * 50))/" \
      -e "s#^metrics_subdir: .*#metrics_subdir: ../../$OUT/out/{task}/s$shard#" configs/sweep_by_delay_robomimic_val.yaml > $OUT/configs/robomimic_s$shard.yaml
done
job=0
for shard in 0 1 2 3; do
  for method in $METHODS; do
    for delay in 0 1 2 4 7; do
      for task in tool_hang_ph square_ph; do
        echo "/opt/venv_robosuite12/bin/python3 $OUT/configs/robomimic_s$shard.yaml $task $method $delay $((job % 20)) ${task}_${method}_d${delay}_s$shard" >> $JOBS
        job=$((job + 1))
      done
      echo "python3 $OUT/configs/pusht_s$shard.yaml pusht $method $delay $((job % 20)) pusht_${method}_d${delay}_s$shard" >> $JOBS
      job=$((job + 1))
    done
  done
done
wc -l $JOBS
