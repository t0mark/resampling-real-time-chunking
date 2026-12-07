#!/usr/bin/env bash
# 개선안 폐루프: 변형 2개 × d 2개 = 4 프로세스, NPU 0~3, 각 200 에피소드
cd /workspace/rs_rtc
mkdir -p _tmp/rs_diag/logs
npu=0
for variant in B_kalman300 B_kalman1000; do
  for delay in 4 7; do
    PYTHONPATH=src python3 _tmp/rs_diag/eval_closed.py --variant $variant --delay $delay --npu-device $npu \
      > _tmp/rs_diag/logs/closed_${variant}_d${delay}.log 2>&1 &
    npu=$((npu + 1))
  done
done
wait
echo "ALL DONE $(date)"
