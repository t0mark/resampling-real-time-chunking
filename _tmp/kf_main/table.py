import csv, glob, os, statistics as st
base = "/workspace/rs_rtc/results/metrics/eval_async"
methods = ["naive_async", "bid_n64_eta05", "rs_rtc_n64", "rs_rtc_kf_n64", "rtc_paper"]
for d in [0, 1, 2, 4, 7]:
    for m in methods:
        p = f"{base}/{m}_d{d}.csv"
        if not os.path.exists(p): continue
        rows = list(csv.DictReader(open(p)))
        n = len(rows)
        succ = 100 * sum(float(r["success"]) for r in rows) / n
        def mean(k):
            v = [float(r[k]) for r in rows if k in r and r[k] not in ("", "nan")]
            return st.mean(v) if v else float("nan")
        print(f"d={d} {m:15s} n={n} succ={succ:5.1f} jump={mean('boundary_jump_px'):6.2f} exec={mean('mean_executed_prefix_cost'):.4f}")
