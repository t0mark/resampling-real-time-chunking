#!/usr/bin/env bash
# 개선안 폐루프: 변형 6개 × d 2개 = 12 프로세스, NPU 0~11, 각 200 에피소드
cd /workspace/rs_rtc
mkdir -p _tmp/rs_diag/logs
npu=0
for variant in rs64 C_replace B_kalman3 B_kalman10 B_kalman30 B_kalman100; do
  for delay in 4 7; do
    PYTHONPATH=src python3 _tmp/rs_diag/eval_closed.py --variant $variant --delay $delay --npu-device $npu \
      > _tmp/rs_diag/logs/closed_${variant}_d${delay}.log 2>&1 &
    npu=$((npu + 1))
  done
done
wait
echo "ALL DONE $(date)"
