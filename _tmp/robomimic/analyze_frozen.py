import csv, math, statistics as st, sys
task = sys.argv[1]
base = f"/home/jairlab/hw/rs_rtc/results/metrics/eval_async_{task}"
methods = ["naive_async", "bid_n64_eta05", "bid_n64_eta05_frozen", "rs_rtc_n64", "rs_rtc_n64_frozen", "rs_rtc_kf_n64", "rs_rtc_kf_n64_frozen"]
def load(m, d): return {int(r["env_seed"]): r for r in csv.DictReader(open(f"{base}/{m}_d{d}.csv"))}
def t_paired(a, b, k):
    d = [float(a[s][k]) - float(b[s][k]) for s in a if s in b and a[s].get(k) not in ("", None) and b[s].get(k) not in ("", None)]
    sd = st.stdev(d); return st.mean(d) / (sd / math.sqrt(len(d))) if sd > 0 else float("nan")
print(f"### {task}: succ% (t vs naive) | jump | exec")
for d in [0, 1, 2, 4, 7]:
    naive = load("naive_async", d); line = [f"d={d}"]
    for m in methods:
        r = load(m, d); succ = 100 * st.mean(int(x["success"]) for x in r.values())
        jump = st.mean(float(x["boundary_jump_px"]) for x in r.values())
        ex = [float(x["mean_executed_prefix_cost"]) for x in r.values() if x.get("mean_executed_prefix_cost")]
        t = t_paired(r, naive, "success") if m != "naive_async" else 0
        line.append(f"{m}: {succ:.1f}({t:+.1f}) j={jump:.4f} e={st.mean(ex) if ex else float('nan'):.4f}")
    print("\n  ".join(line))
