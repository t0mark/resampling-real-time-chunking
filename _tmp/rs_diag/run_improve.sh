#!/usr/bin/env bash
# 개선안 진단: d 4개 × shard 4개 (shard 당 25 에피소드) = 16 프로세스, NPU 0~15
cd /workspace/rs_rtc
npu=0
for delay in 1 2 4 7; do
  for shard in 0 1 2 3; do
    start=$((shard * 25)); end=$((start + 25))
    PYTHONPATH=src python3 _tmp/rs_diag/diag_improve.py --delay $delay --episodes $start $end \
      --npu-device $npu --shard $shard > _tmp/rs_diag/logs/improve_d${delay}_s${shard}.log 2>&1 &
    npu=$((npu + 1))
  done
done
wait
echo "ALL DONE $(date)"
