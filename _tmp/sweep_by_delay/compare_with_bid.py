"""RS-RTC vs BID 비교 (검증 seed, 임시). 규칙은 BID 결과를 보기 전에 고정.

주 비교 (같은 가중치 조건, 같은 seed 짝 비교):
  확정 구간만: rs_rtc_n64_frozen_l1000 vs bid_n64_eta05_frozen   (보조: rs_rtc_n64_frozen_l100)
  기존 가중치: rs_rtc_n64 vs bid_n64_eta05
지표: 과제별 공식 지표 (PushT 덮은 비율, robomimic 성공률) + 세 과제 합산 성공률
유의 기준: |t| ≥ 2. 유의하게 나은 지연이 있으면 새 seed 로 확증 실험 대상.
"""
import csv, math, statistics as st, sys
sys.path.insert(0, ".")
from select_by_delay import ROOT, OUT, TASKS, DELAYS, load, paired_t, merge
import select_by_delay

PAIRS = [("확정 구간만 λ1000", "rs_rtc_n64_frozen_l1000", "bid_n64_eta05_frozen"),
         ("확정 구간만 λ100 (보조)", "rs_rtc_n64_frozen_l100", "bid_n64_eta05_frozen"),
         ("기존 가중치", "rs_rtc_n64", "bid_n64_eta05")]

if "--merge" in sys.argv:
    select_by_delay.METHODS = ["bid_n64_eta05", "bid_n64_eta05_frozen"]
    for task, (subdir, _) in TASKS.items():
        merge(task, subdir)
    print("병합 완료"); sys.exit()

for label, rs, bid in PAIRS:
    print(f"\n## {label}: {rs} vs {bid}")
    for delay in DELAYS:
        cells, pooled = [], []
        for task, (subdir, key) in TASKS.items():
            a, b = load(subdir, rs, delay), load(subdir, bid, delay)
            ma, mb = (st.mean(float(r[key]) for r in x.values()) for x in (a, b))
            cells.append(f"{task} {ma:.3f} vs {mb:.3f} (t={paired_t(a, b, key):+.1f})")
            pooled += [int(a[s]["success"]) - int(b[s]["success"]) for s in a]
        t = st.mean(pooled) / (st.stdev(pooled) / math.sqrt(len(pooled)))
        print(f"d={delay}: " + " | ".join(cells) + f" || 3과제 합산 성공률 {100*st.mean(pooled):+.1f}%p t={t:+.1f}")
