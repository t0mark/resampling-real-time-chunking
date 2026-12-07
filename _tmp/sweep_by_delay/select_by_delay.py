"""검증 스윕 병합·선택 (임시).

1. shard CSV 병합 → results/metrics/sweep_by_delay_val (PushT), sweep_by_delay_val_{task} (robomimic)
2. 선택 규칙 (실험 전 고정)
   - 주 지표: robomimic 성공률, PushT 덮은 비율 (최대 보상) 평균
   - 최고 후보와 같은 seed 짝 비교에서 유의한 차이 (|t| ≥ 2) 가 없는 후보 중 가장 단순한 것을 선택
   - 단순한 순서: naive_async → rs_rtc_n64_frozen_l100 → rs_rtc_n64_frozen_l1000 → rs_rtc_n64
"""
import csv, math, statistics as st, sys
from pathlib import Path

ROOT = Path("/workspace/rs_rtc") if Path("/workspace/rs_rtc").exists() else Path(__file__).resolve().parents[2]
OUT = ROOT / "_tmp" / "sweep_by_delay" / "out"
METHODS = ["naive_async", "rs_rtc_n64_frozen_l100", "rs_rtc_n64_frozen_l1000", "rs_rtc_n64"]
TASKS = {"pusht": ("sweep_by_delay_val", "max_reward"), "square_ph": ("sweep_by_delay_val_square_ph", "success"),
         "tool_hang_ph": ("sweep_by_delay_val_tool_hang_ph", "success")}
DELAYS = [0, 1, 2, 4, 7]


def merge(task, subdir):
    target = ROOT / "results" / "metrics" / subdir
    target.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        for delay in DELAYS:
            rows = []
            for shard in range(4):
                rows += list(csv.DictReader(open(OUT / task / f"s{shard}" / f"{method}_d{delay}.csv")))
            rows.sort(key=lambda r: int(r["env_seed"]))
            for index, row in enumerate(rows):
                row["episode"] = index
            with open(target / f"{method}_d{delay}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)


def load(subdir, method, delay):
    return {int(r["env_seed"]): r for r in csv.DictReader(open(ROOT / "results" / "metrics" / subdir / f"{method}_d{delay}.csv"))}


def paired_t(a, b, key):
    diffs = [float(a[s][key]) - float(b[s][key]) for s in a]
    sd = st.stdev(diffs)
    return st.mean(diffs) / (sd / math.sqrt(len(diffs))) if sd > 0 else 0.0


if __name__ == "__main__":
    if "--merge" in sys.argv:
        for task, (subdir, _) in TASKS.items():
            merge(task, subdir)
        print("병합 완료")
        sys.exit()
    selection = {}
    for task, (subdir, key) in TASKS.items():
        print(f"\n## {task} (주 지표 {key}, 검증 200 ep)")
        for delay in DELAYS:
            data = {m: load(subdir, m, delay) for m in METHODS}
            means = {m: st.mean(float(r[key]) for r in data[m].values()) for m in METHODS}
            success = {m: 100 * st.mean(int(r["success"]) for r in data[m].values()) for m in METHODS}
            best = max(METHODS, key=lambda m: means[m])
            chosen = next(m for m in METHODS if m == best or abs(paired_t(data[m], data[best], key)) < 2)
            selection[(task, delay)] = chosen
            cells = " | ".join(f"{m}: {means[m]:.3f}" + (f" (성공 {success[m]:.1f})" if key != "success" else "") +
                               f" t={paired_t(data[m], data[best], key):+.1f}" for m in METHODS)
            print(f"d={delay}: 최고 {best}, 선택 {chosen}\n    {cells}")
    print("\n## 선택 결과 (과제 × 지연)")
    for (task, delay), method in selection.items():
        print(f"{task} d={delay}: {method}")
