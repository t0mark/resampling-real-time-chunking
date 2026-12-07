"""개선안 폐루프 집계: _tmp/rs_diag/closed/*.csv 와 기존 eval_async (bid_n64_eta05, naive_async) 앞 200 에피소드 비교."""
import csv
import math
import statistics
from pathlib import Path

DIAG_DIR = Path(__file__).resolve().parent / "closed"
EVAL_DIR = Path(__file__).resolve().parents[2] / "results" / "metrics" / "eval_async"
VARIANTS = ["rs64", "C_replace", "B_kalman3", "B_kalman10", "B_kalman30", "B_kalman100", "B_kalman300", "B_kalman1000"]
REFERENCES = ["naive_async", "bid_n64_eta05"]


def load_rows(path, episode_count):
    """env_seed → 행 (앞 episode_count 에피소드)."""
    rows = list(csv.DictReader(open(path)))[:episode_count]
    return {row["env_seed"]: row for row in rows}


def wilson_interval(success_count, total):
    """성공률 Wilson 95 % 구간 (%)."""
    rate = success_count / total
    center = (rate + 1.96 ** 2 / (2 * total)) / (1 + 1.96 ** 2 / total)
    half = 1.96 * math.sqrt(rate * (1 - rate) / total + 1.96 ** 2 / (4 * total ** 2)) / (1 + 1.96 ** 2 / total)
    return f"{100 * rate:5.1f} [{100 * (center - half):4.1f}, {100 * (center + half):4.1f}]"


for delay in [4, 7]:
    # 결과 로드 (변형 결과의 에피소드 수에 맞춤)
    results = {}
    for variant in VARIANTS:
        path = DIAG_DIR / f"{variant}_d{delay}.csv"
        if path.exists():
            results[variant] = load_rows(path, 10 ** 6)
    if not results:
        continue
    episode_count = min(len(rows) for rows in results.values())
    for reference in REFERENCES:
        results[reference] = load_rows(EVAL_DIR / f"{reference}_d{delay}.csv", episode_count)
    seeds = sorted(set.intersection(*[set(rows) for rows in results.values()]))
    bid_rows = results["bid_n64_eta05"]

    print(f"\n===== d={delay}: {len(seeds)} 에피소드 (Δ, t 는 bid_n64_eta05 대비 대응 비교) =====")
    print(f"{'방법':14s} {'성공률 % [95% CI]':22s} {'경계 px':>8s} {'Δ경계 (t)':>16s} {'내부 px':>8s} "
          f"{'일관성':>8s} {'Δ일관성 % (t)':>18s} {'최대보상':>8s} {'생성 ms':>8s}")
    for method in REFERENCES + VARIANTS:
        if method not in results:
            continue
        rows = results[method]
        success_count = sum(int(rows[seed]["success"]) for seed in seeds)
        jump = statistics.mean(float(rows[seed]["boundary_jump_px"]) for seed in seeds)
        interior = statistics.mean(float(rows[seed]["interior_step_px"]) for seed in seeds)
        consistency = statistics.mean(float(rows[seed]["mean_executed_prefix_cost"]) for seed in seeds)
        reward = statistics.mean(float(rows[seed]["max_reward"]) for seed in seeds)
        latency = statistics.mean(float(rows[seed]["generation_p50_ms"]) for seed in seeds)

        # bid 대비 대응 차이
        cells = []
        for metric, relative in [("boundary_jump_px", False), ("mean_executed_prefix_cost", True)]:
            differences = [float(rows[seed][metric]) - float(bid_rows[seed][metric]) for seed in seeds]
            mean_difference = statistics.mean(differences)
            standard_error = statistics.stdev(differences) / math.sqrt(len(differences))
            t_value = mean_difference / standard_error if standard_error > 0 else 0.0
            if relative:
                reference_mean = statistics.mean(float(bid_rows[seed][metric]) for seed in seeds)
                cells.append(f"{100 * mean_difference / reference_mean:+6.1f} ({t_value:+5.1f})")
            else:
                cells.append(f"{mean_difference:+6.2f} ({t_value:+5.1f})")
        print(f"{method:14s} {wilson_interval(success_count, len(seeds)):22s} {jump:8.2f} {cells[0]:>16s} "
              f"{interior:8.2f} {consistency:8.4f} {cells[1]:>18s} {reward:8.3f} {latency:8.1f}")
