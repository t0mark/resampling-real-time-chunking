#!/usr/bin/env bash
# executed_prefix_cost 재실험 (NPU): 3 방법 × 5 지연 = 15 프로세스, NPU 0~14 + naive d4 렌더 (NPU 15)
cd /workspace/rs_rtc
LOG_DIR=_tmp/rerun/logs
mkdir -p "$LOG_DIR"
npu=0
for method in naive_async bid_n64 rs_rtc_n64; do
  for delay in 0 1 2 4 7; do
    nohup python3 scripts/eval_npu.py --methods $method --delays $delay --npu-device $npu \
      > "$LOG_DIR/${method}_d${delay}.log" 2>&1 &
    npu=$((npu + 1))
  done
done
nohup python3 scripts/eval_npu.py --config configs/render.yaml --methods naive_async --render --npu-device 15 \
  > "$LOG_DIR/render_naive_async_d4.log" 2>&1 &
wait
echo "ALL DONE $(date)" > "$LOG_DIR/DONE"
