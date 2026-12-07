"""새 로직 BID (저자 bidirectional_sampler, weak 없음) 재평가 비교 (검증 seed, 임시).

1. --merge: shard 출력 병합 → results/metrics/sweep_by_delay_val*/bid_n64_eta05_d*.csv
2. 비교 (같은 seed 짝 비교, |t| ≥ 2 유의): 새 BID vs 옛 BID (old_bid_logic/), naive, RS-RTC 3종
   지표: 과제별 공식 지표 (PushT 덮은 비율, robomimic 성공률) + 세 과제 합산 성공률
"""
import csv
import math
import statistics as st
import sys

sys.path.insert(0, ".")
import select_by_delay
from select_by_delay import ROOT, TASKS, DELAYS, load, paired_t, merge

NEW_BID = "bid_n64_eta05"
OLD_BID = "old_bid_logic/bid_n64_eta05"
OPPONENTS = [("옛 BID (RTC 가중 argmin)", OLD_BID), ("naive", "naive_async"),
             ("RS 확정 λ100", "rs_rtc_n64_frozen_l100"), ("RS 확정 λ1000", "rs_rtc_n64_frozen_l1000"),
             ("RS 기존 가중치", "rs_rtc_n64")]

if "--merge" in sys.argv:
    select_by_delay.METHODS = [NEW_BID]
    for task, (subdir, _) in TASKS.items():
        merge(task, subdir)
    print("병합 완료")
    sys.exit()

# 지연별 평균 (새 BID 와 비교 대상)
print("## 평균 (PushT 덮은 비율 / robomimic 성공률)")
for delay in DELAYS:
    cells = []
    for task, (subdir, key) in TASKS.items():
        values = {name: st.mean(float(r[key]) for r in load(subdir, method, delay).values())
                  for name, method in [("새BID", NEW_BID)] + OPPONENTS}
        cells.append(f"{task}: " + " ".join(f"{name}={value:.3f}" for name, value in values.items()))
    print(f"d={delay}\n    " + "\n    ".join(cells))

# 새 BID − 비교 대상 짝 비교
for label, method in OPPONENTS:
    print(f"\n## 새 BID − {label}")
    for delay in DELAYS:
        cells, pooled = [], []
        for task, (subdir, key) in TASKS.items():
            new_rows, other_rows = load(subdir, NEW_BID, delay), load(subdir, method, delay)
            difference = st.mean(float(new_rows[s][key]) - float(other_rows[s][key]) for s in new_rows)
            cells.append(f"{task} {difference:+.3f} (t={paired_t(new_rows, other_rows, key):+.1f})")
            pooled += [int(new_rows[s]["success"]) - int(other_rows[s]["success"]) for s in new_rows]
        pooled_t = st.mean(pooled) / (st.stdev(pooled) / math.sqrt(len(pooled))) if st.stdev(pooled) > 0 else 0.0
        print(f"d={delay}: " + " | ".join(cells) + f" || 합산 성공률 {100 * st.mean(pooled):+.1f}%p t={pooled_t:+.1f}")
