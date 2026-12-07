"""shard CSV 를 results/metrics/eval_async_{task}/{방법}_d{지연}.csv 로 병합 (episode 번호 재부여)."""
import csv, sys
from pathlib import Path
root = Path("/workspace/rs_rtc")
task = sys.argv[1]
for method in ["bid_n64_eta05_frozen", "rs_rtc_n64_frozen", "rs_rtc_kf_n64_frozen"]:
    for d in [0, 1, 2, 4, 7]:
        rows = []
        for shard in range(4):
            rows += list(csv.DictReader(open(root / f"_tmp/robomimic/frozen_main/out_{task}/s{shard}/{method}_d{d}.csv")))
        rows.sort(key=lambda r: int(r["env_seed"]))
        for index, row in enumerate(rows):
            row["episode"] = index
        out = root / f"results/metrics/eval_async_{task}/{method}_d{d}.csv"
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(out.name, len(rows))
