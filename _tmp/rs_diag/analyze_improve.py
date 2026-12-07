"""개선안 진단 집계: _tmp/rs_diag/out_improve/chunks_d*_s*.csv → bid64 대비 대응 비교 표."""
import collections
import csv
import glob
import math
import statistics
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "out_improve"
VARIANTS = ["bid64", "rs64", "A_adapt", "B_kalman", "B_kalman10", "C_replace", "AB"]
METRICS = ["weighted_cost", "executed_cost", "boundary_jump", "interior_step"]

for delay in [1, 2, 4, 7]:
    # (env_seed, chunk) → 변형 → 행
    chunk_rows = collections.defaultdict(dict)
    for path in glob.glob(str(OUT_DIR / f"chunks_d{delay}_s*.csv")):
        for row in csv.DictReader(open(path)):
            chunk_rows[(row["env_seed"], row["chunk"])][row["variant"]] = row
    chunks = [c for c in chunk_rows.values() if all(v in c for v in VARIANTS)]
    if not chunks:
        continue
    print(f"\n===== d={delay}: chunk {len(chunks)}개 (bid64 대비 변화 %, t) =====")
    print(f"{'변형':11s} " + " ".join(f"{m:>22s}" for m in METRICS) + "  resample  final_λ")

    # 변형별 bid64 대비 대응 비교
    for variant in VARIANTS:
        cells = []
        for metric in METRICS:
            differences = [float(c[variant][metric]) - float(c["bid64"][metric]) for c in chunks]
            mean_difference = statistics.mean(differences)
            standard_error = statistics.stdev(differences) / math.sqrt(len(differences))
            reference_mean = statistics.mean(float(c["bid64"][metric]) for c in chunks)
            t_value = mean_difference / standard_error if standard_error > 0 else 0.0
            cells.append(f"{mean_difference / reference_mean:+7.1%} (t={t_value:+6.1f})")
        resample = statistics.mean(float(c[variant]["resample_count"]) for c in chunks)
        lambda_values = [float(c[variant]["final_lambda"]) for c in chunks if c[variant]["final_lambda"] != "nan"]
        final_lambda = f"{statistics.median(lambda_values):.0f}" if lambda_values else "-"
        print(f"{variant:11s} " + " ".join(f"{cell:>22s}" for cell in cells) + f"  {resample:8.2f}  {final_lambda:>7s}")
