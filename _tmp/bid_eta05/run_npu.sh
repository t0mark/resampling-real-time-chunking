#!/usr/bin/env bash
# BID eta=0.5 재실험 (NPU): 5 지연 = 5 프로세스, NPU 0~4
cd /workspace/rs_rtc
LOG_DIR=_tmp/bid_eta05/logs
mkdir -p "$LOG_DIR"
npu=0
for delay in 0 1 2 4 7; do
  python3 scripts/eval_npu.py --methods bid_n64_eta05 --delays $delay --npu-device $npu \
    > "$LOG_DIR/bid_n64_eta05_d${delay}.log" 2>&1 &
  npu=$((npu + 1))
done
wait
echo "ALL DONE $(date)" > "$LOG_DIR/DONE"
