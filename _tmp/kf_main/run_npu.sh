#!/usr/bin/env bash
# RS-RTC + Kalman move 본 실험 (NPU): 5 지연 = 5 프로세스, NPU 0~4, 500 에피소드
cd /workspace/rs_rtc
LOG_DIR=_tmp/kf_main/logs
npu=0
for delay in 0 1 2 4 7; do
  python3 scripts/eval_npu.py --methods rs_rtc_kf_n64 --delays $delay --npu-device $npu \
    > "$LOG_DIR/rs_rtc_kf_n64_d${delay}.log" 2>&1 &
  npu=$((npu + 1))
done
wait
echo "ALL DONE $(date)"
