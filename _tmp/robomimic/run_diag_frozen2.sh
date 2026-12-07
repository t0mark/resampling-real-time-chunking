#!/usr/bin/env bash
# 1) d=0 확정 구간만: BID η0, RS-RTC × shard 0~9
# 2) d=4 추가 seed (shard 10~19): BID·RS-RTC 확정 구간만 + naive·BID·RS-RTC 기존 가중치 (짝 비교용)
cd /home/jairlab/hw/rs_rtc
job=0
launch() {
  sudo -n docker exec -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin \
    -w /workspace/rs_rtc airlab_hw_rtc /opt/venv_robosuite12/bin/python3 _tmp/robomimic/diag_frozen.py \
    --method $1 --weights $2 --task tool_hang_ph --delay $3 --shard $4 --device $((job % 20)) \
    > _tmp/robomimic/diag_frozen/$1_$2_d$3_s$4.log 2>&1 &
  job=$((job + 1))
}
for shard in $(seq 0 9); do
  for method in bid_n64 rs_rtc_n64; do launch $method frozen 0 $shard; done
done
for shard in $(seq 10 19); do
  for method in bid_n64 rs_rtc_n64; do launch $method frozen 4 $shard; launch $method soft 4 $shard; done
  launch naive_async soft 4 $shard
done
wait
