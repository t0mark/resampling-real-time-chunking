"""개루프 진단 결과 집계: _tmp/rs_diag/out/chunks_d*_s*.csv → 콘솔 표."""
import collections
import csv
import glob
import math
import statistics
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "out"
VARIANTS = ["bid64", "rs64", "rs64_const", "rs64_ess08", "rs64_l3000", "bid16", "rs16"]


def paired_t(differences):
    """대응 차이 평균과 t 값."""
    mean_difference = statistics.mean(differences)
    standard_error = statistics.stdev(differences) / math.sqrt(len(differences))
    return mean_difference, (mean_difference / standard_error if standard_error > 0 else float("nan"))


for delay in [1, 2, 4, 7]:
    # (env_seed, chunk) → 변형 → 행
    chunk_rows = collections.defaultdict(dict)
    for path in glob.glob(str(OUT_DIR / f"chunks_d{delay}_s*.csv")):
        for row in csv.DictReader(open(path)):
            chunk_rows[(row["env_seed"], row["chunk"])][row["variant"]] = row
    if not chunk_rows:
        continue
    chunks = list(chunk_rows.values())
    print(f"\n===== d={delay}: chunk {len(chunks)}개 =====")

    # 1. resampling 0 회 chunk 의 rs64 == bid64
    no_resample = [c for c in chunks if int(c["rs64"]["resample_count"]) == 0]
    identical = sum(1 for c in no_resample if float(c["rs64"]["diff_vs_bid64"]) < 1e-6)
    print(f"[1] rs64 resampling 0회 chunk 비율 {len(no_resample) / len(chunks):.1%}, 그중 bid64 와 출력 동일 {identical}/{len(no_resample)}")

    # 2. resampling step 분포
    for variant in ["rs64", "rs64_const", "rs64_ess08", "rs64_l3000", "rs16"]:
        step_counter = collections.Counter()
        for c in chunks:
            step_counter.update(int(step) for step in c[variant]["resample_steps"].split())
        total = sum(step_counter.values())
        distribution = " ".join(f"{step}:{step_counter[step] / total:.0%}" for step in range(9)) if total else "-"
        any_ratio = sum(1 for c in chunks if int(c[variant]["resample_count"]) > 0) / len(chunks)
        print(f"[2] {variant:11s} resampling 있는 chunk {any_ratio:.0%}, step 분포 {distribution}")

    # 3~4. 변형별 cost (bid64 대비, 같은 chunk 대응)
    for metric in ["weighted_cost", "executed_cost"]:
        print(f"[3] {metric}")
        bid_mean = statistics.mean(float(c["bid64"][metric]) for c in chunks)
        for variant in VARIANTS:
            values = [float(c[variant][metric]) for c in chunks]
            reference = "bid16" if variant == "rs16" else "bid64"
            differences = [float(c[reference][metric]) - float(c[variant][metric]) for c in chunks]
            mean_difference, t_value = paired_t(differences)
            reference_mean = statistics.mean(float(c[reference][metric]) for c in chunks)
            print(f"    {variant:11s} 평균 {statistics.mean(values):.5f} | {reference} 대비 {mean_difference / reference_mean:+.1%} (t={t_value:.1f})")

        # resampling 있는 chunk 만
        resampled = [c for c in chunks if int(c["rs64"]["resample_count"]) > 0]
        if len(resampled) > 2:
            mean_difference, t_value = paired_t([float(c["bid64"][metric]) - float(c["rs64"][metric]) for c in resampled])
            reference_mean = statistics.mean(float(c["bid64"][metric]) for c in resampled)
            print(f"    (rs64 resampling 있는 chunk {len(resampled)}개만) bid64 대비 {mean_difference / reference_mean:+.1%} (t={t_value:.1f})")
