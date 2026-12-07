"""저자 BID vs 우리 BID (bid_n64_eta05) vs RS-RTC (rs_rtc_n64): 같은 환경 seed 짝지은 t (공식 지표)."""
import csv, glob, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
# 과제 → (공식 지표 열, 지연 목록)
TASKS = {"pusht": ("success", [0, 1, 2, 4, 7]), "square_ph": ("success", [0, 1, 2, 4, 7]),
         "tool_hang_ph": ("success", [0, 1, 2, 4, 7]), "block_pushing": ("mean_score", [0, 1, 2, 3]),
         "kitchen": ("mean_score", [0, 1, 2, 4, 7]), "transport_ph": ("success", [0, 1, 2, 4, 7])}


def existing_files(task, method, delay):
    if task == "pusht":
        return [ROOT / "results/metrics/eval_async" / f"{method}_d{delay}.csv"]
    if task in ("square_ph", "tool_hang_ph"):
        return [ROOT / f"results/metrics/eval_async_{task}" / f"{method}_d{delay}.csv"]
    return sorted(glob.glob(str(HERE.parent / "multimodal/out/main" / task / f"{method}_d{delay}_s*.csv")))


def load(files, column):
    values = {}
    for path in files:
        for row in csv.DictReader(open(path)):
            values[int(row["env_seed"])] = float(row[column])
    return values


def paired(a, b):
    """평균 차 (a−b), 짝지은 t."""
    seeds = sorted(set(a) & set(b))
    diffs = [a[s] - b[s] for s in seeds]
    n = len(diffs); mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1) if n > 1 else 0
    t = mean / math.sqrt(var / n) if var > 0 else 0.0
    return n, mean, t


for task, (column, delays) in TASKS.items():
    print(f"\n== {task} ({column})")
    print(" d |  n  | 저자BID | 우리BID | RS-RTC | 저자−우리 (t) | RS−저자 (t)")
    for delay in delays:
        author = load(sorted(glob.glob(str(HERE / "out" / task / f"bid_author_d{delay}_s*.csv"))), column)
        ours = load(existing_files(task, "bid_n64_eta05", delay), column)
        rs = load(existing_files(task, "rs_rtc_n64", delay), column)
        if not author:
            continue
        common = set(author) & set(ours) & set(rs)
        mean = lambda v: sum(v[s] for s in common) / len(common)
        n1, d1, t1 = paired(author, ours); n2, d2, t2 = paired(rs, author)
        print(f" {delay} | {len(common):3d} | {mean(author):.3f}  | {mean(ours):.3f}  | {mean(rs):.3f} | "
              f"{d1:+.3f} ({t1:+.1f})  | {d2:+.3f} ({t2:+.1f})")
