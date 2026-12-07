#!/usr/bin/env bash
# 본 비교 작업 목록: 5 방법 × 지연 × 4 shard (50 ep) → jobs_main.txt (한 줄 = task method delay shard device)
cd "$(dirname "$0")"
rm -f jobs_main.txt; job=0
for shard in 0 1 2 3; do
  for method in naive_async bid_n64_eta05 bid_n64_eta05_frozen rs_rtc_n64 rs_rtc_n64_frozen_l1000; do
    for delay in 0 1 2 3; do echo "block_pushing $method $delay $shard $((job % 20))" >> jobs_main.txt; job=$((job + 1)); done
    for task in kitchen transport_ph; do
      for delay in 0 1 2 4 7; do echo "$task $method $delay $shard $((job % 20))" >> jobs_main.txt; job=$((job + 1)); done
    done
  done
done
wc -l jobs_main.txt
