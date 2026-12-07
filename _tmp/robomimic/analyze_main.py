import csv, math, statistics as st
base = "/home/jairlab/hw/rs_rtc/results/metrics"
methods = ["naive_async", "bid_n64_eta05", "rs_rtc_n64", "rs_rtc_kf_n64"]
def load(task, m, d):
    return {int(r["env_seed"]): r for r in csv.DictReader(open(f"{base}/eval_async_{task}/{m}_d{d}.csv"))}
def wilson(k, n, z=1.96):
    p = k / n; c = (p + z*z/(2*n)) / (1 + z*z/n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return 100*(c-h), 100*(c+h)
def fmean(rows, k):
    v = [float(r[k]) for r in rows if r.get(k) not in (None, "", "nan")]
    return st.mean(v) if v else float("nan")
def paired_t(a, b, k):
    diffs = [float(a[s][k]) - float(b[s][k]) for s in a if a[s].get(k) not in ("", "nan", None) and b[s].get(k) not in ("", "nan", None)]
    if len(diffs) < 3: return float("nan")
    sd = st.stdev(diffs); return st.mean(diffs) / (sd / math.sqrt(len(diffs))) if sd > 0 else float("nan")
for task in ["square_ph", "tool_hang_ph"]:
    print(f"\n### {task}")
    print("d | method | succ% [CI] | jump | interior | exec_cost | p50ms | t_jump_vs_bid | t_succ_vs_bid")
    for d in [0, 1, 2, 4, 7]:
        bid = load(task, "bid_n64_eta05", d)
        for m in methods:
            rows = load(task, m, d); vals = list(rows.values()); n = len(vals); k = sum(int(r["success"]) for r in vals)
            lo, hi = wilson(k, n)
            tj = paired_t(rows, bid, "boundary_jump_px") if m != "bid_n64_eta05" else float("nan")
            ts = paired_t(rows, bid, "success") if m != "bid_n64_eta05" else float("nan")
            print(f"{d} | {m} | {100*k/n:.1f} [{lo:.0f},{hi:.0f}] | {fmean(vals,'boundary_jump_px'):.4f} | {fmean(vals,'interior_step_px'):.4f} | "
                  f"{fmean(vals,'mean_executed_prefix_cost'):.5f} | {fmean(vals,'generation_p50_ms'):.1f} | {tj:.1f} | {ts:.1f}")
