"""다중 모드 과제 본 비교 분석 (임시). 주 비교: 같은 가중치의 RS-RTC vs BID (같은 seed 짝 비교, |t| ≥ 2)."""
import csv, glob, math, statistics as st
DELAYS = {"block_pushing": [0, 1, 2, 3], "kitchen": [0, 1, 2, 4, 7], "transport_ph": [0, 1, 2, 4, 7]}
METRICS = {"block_pushing": ["mean_score", "p1", "p2"], "kitchen": ["mean_score", "p5"], "transport_ph": ["mean_score"]}
METHODS = ["naive_async", "bid_n64_eta05", "bid_n64_eta05_frozen", "rs_rtc_n64", "rs_rtc_n64_frozen_l1000"]
PAIRS = [("기존 가중치", "rs_rtc_n64", "bid_n64_eta05"), ("확정 구간만", "rs_rtc_n64_frozen_l1000", "bid_n64_eta05_frozen")]

def load(task, method, delay):
    rows = {}
    for f in glob.glob(f"out/main/{task}/{method}_d{delay}_s*.csv"):
        for r in csv.DictReader(open(f)): rows[int(r["env_seed"])] = r
    return rows

def paired_t(a, b, key):
    d = [float(a[s][key]) - float(b[s][key]) for s in a if s in b]
    sd = st.stdev(d); return (st.mean(d), st.mean(d) / (sd / math.sqrt(len(d))) if sd > 0 else 0.0, len(d))

for task, delays in DELAYS.items():
    print(f"\n######## {task} (공식 지표: {METRICS[task]})")
    for delay in delays:
        data = {m: load(task, m, delay) for m in METHODS}
        means = " | ".join(f"{m}: " + "/".join(f"{st.mean(float(r[k]) for r in data[m].values()):.3f}" for k in METRICS[task]) for m in METHODS)
        print(f"d={delay} (n={len(data['naive_async'])}) {means}")
        for label, rs, bid in PAIRS:
            cells = [f"{k} {100*dm:+.1f}%p t={t:+.1f}" for k in METRICS[task] for dm, t, n in [paired_t(data[rs], data[bid], k)]]
            print(f"    RS vs BID [{label}]: " + ", ".join(cells))
