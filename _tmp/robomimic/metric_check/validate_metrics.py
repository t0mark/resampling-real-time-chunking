"""2~4 단계 검증 분석 (임시)."""
import csv, glob, math, statistics as st
STAGES = {"square_ph": ["nut_grasped", "nut_lifted", "nut_over_peg", "success"],
          "tool_hang_ph": ["frame_grasped", "frame_assembled", "tool_grasped", "success"]}
CONT = ["eef_rms_jerk", "eef_ldlj", "eef_max_stall_steps"]

def load(label, task, method):
    rows = []
    for f in sorted(glob.glob(f"out/{label}/{task}/{method}_d4_s*.csv")):
        rows += list(csv.DictReader(open(f)))
    return rows

def stage_rates(rows, task):
    return [100 * st.mean(int(r[f"stage_{s}_step"]) >= 0 for r in rows) for s in STAGES[task]]

def mean(rows, k): return st.mean(float(r[k]) for r in rows if r[k] not in ("nan", ""))

def welch(a, b):
    if len(a) < 3 or len(b) < 3: return float("nan")
    return (st.mean(a) - st.mean(b)) / math.sqrt(st.variance(a) / len(a) + st.variance(b) / len(b))

for task in ["square_ph", "tool_hang_ph"]:
    print(f"\n######## {task}")
    base = {m: load("base", task, m) for m in ["naive_async", "bid_n64_eta05", "rs_rtc_n64"]}
    # 1단계 일부: 공식 성공 ↔ 마지막 단계 일치
    mism = sum((int(r["success"]) == 1) != (int(r["stage_success_step"]) >= 0) for rows in base.values() for r in rows)
    print(f"[1] 공식 성공 vs 마지막 단계 불일치: {mism} / {sum(len(v) for v in base.values())}")

    # 2단계 재현성
    print("[2] 재현성 (seed0 → seed1) vs 방법 차이 (naive → RS)")
    for m in ["naive_async", "rs_rtc_n64"]:
        a, b = base[m], load("reseed", task, m)
        print(f"  {m}: 성공 {100*mean(a,'success'):.1f}→{100*mean(b,'success'):.1f} | 단계 도달% {['%.0f'%x for x in stage_rates(a,task)]} → {['%.0f'%x for x in stage_rates(b,task)]}")
        print("     " + " ".join(f"{k} {mean(a,k):.3f}→{mean(b,k):.3f} (t={welch([float(r[k]) for r in a], [float(r[k]) for r in b]):+.1f})" for k in CONT))
    n, r_ = base["naive_async"], base["rs_rtc_n64"]
    print("  방법 차이 naive→RS: " + " ".join(f"{k} t={welch([float(x[k]) for x in r_], [float(x[k]) for x in n]):+.1f}" for k in CONT)
          + f" | 단계 {['%.0f'%x for x in stage_rates(n,task)]} → {['%.0f'%x for x in stage_rates(r_,task)]}")

    # 3단계 민감도
    print("[3] 민감도 (naive 기준 → 망가뜨림)")
    for label in ["jump", "gripper"]:
        p = load(label, task, "naive_async")
        print(f"  {label}: 성공 {100*mean(n,'success'):.1f}→{100*mean(p,'success'):.1f} | 단계 {['%.0f'%x for x in stage_rates(n,task)]} → {['%.0f'%x for x in stage_rates(p,task)]}")
        print("     " + " ".join(f"{k} {mean(n,k):.3f}→{mean(p,k):.3f} (t={welch([float(r[k]) for r in p], [float(r[k]) for r in n]):+.1f})" for k in CONT))
        first = STAGES[task][0]
        g_n = [int(r[f"stage_{first}_step"]) for r in n if int(r[f"stage_{first}_step"]) >= 0]
        g_p = [int(r[f"stage_{first}_step"]) for r in p if int(r[f"stage_{first}_step"]) >= 0]
        print(f"     첫 단계({first}) 도달 step 평균 {st.mean(g_n):.0f} → {st.mean(g_p):.0f}")

    # 4단계 관련성: 성공/실패 비교 (연속 지표), 단계 k 도달 시 성공 확률
    print("[4] 관련성 (base 3 방법 합쳐서, 성공 vs 실패)")
    allrows = [r for rows in base.values() for r in rows]
    s = [r for r in allrows if r["success"] == "1"]; f = [r for r in allrows if r["success"] == "0"]
    print("  " + " ".join(f"{k} 성공 {mean(s,k):.3f} / 실패 {mean(f,k):.3f} (t={welch([float(r[k]) for r in f], [float(r[k]) for r in s]):+.1f})" for k in CONT))
    for i, stg in enumerate(STAGES[task][:-1]):
        reached = [r for r in allrows if int(r[f"stage_{stg}_step"]) >= 0]
        print(f"  {stg} 도달 {len(reached)}/{len(allrows)} → 성공률 {100*st.mean(int(r['success']) for r in reached) if reached else float('nan'):.1f}%")
    # 실패 에피소드의 최대 도달 단계 분포 (방법별)
    for m, rows in base.items():
        fails = [r for r in rows if r["success"] == "0"]
        dist = [sum(int(r["furthest_stage"]) == k for r in fails) for k in range(len(STAGES[task]))]
        print(f"  실패 {m}: 최대 도달 단계 분포 (0~{len(STAGES[task])-1}) {dist}, 성공률 {100*mean(rows,'success'):.1f}")
