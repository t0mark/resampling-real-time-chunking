"""Tool Hang 프레임 운반·삽입 실패 유형 분석 (임시).

삽입 실패 에피소드를 다음으로 분류:
  A 스스로 놓침  : 프레임을 놓은 뒤 떨어짐, 놓기 직전 그리퍼 명령이 '열기'
  B 미끄러짐     : 프레임을 놓친 뒤 떨어짐, 그리퍼 명령은 '닫기' 유지
  C 접근 실패    : 프레임을 잡은 채 구멍 10 cm 안으로 못 들어감
  D 근접 후 실패 : 10 cm 안까지 접근했으나 삽입 판정 없음 (떨어뜨림 없음)
"""
import glob, statistics as st, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "traces2" / "tool_hang_ph"
DROP_HEIGHT = 0.05      # 놓은 뒤 20 step 안에 이만큼 내려가면 떨어뜨림
APPROACH_DISTANCE = 0.10


def tilt_degrees(quat):
    """프레임 z 축과 세계 z 축 사이 각도 (quat = w, x, y, z)."""
    w, x, y, z = quat
    z_axis_z = 1 - 2 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, z_axis_z))))


def classify(t):
    held = t["stages"][:, 0].astype(bool)
    frame_z = t["frame"][:, 2]
    releases = np.flatnonzero(held[:-1] & ~held[1:]) + 1
    for release in releases:
        end = min(release + 20, len(frame_z) - 1)
        if frame_z[release - 1] - frame_z[release:end + 1].min() > DROP_HEIGHT:
            command = t["gripper_command"][max(release - 5, 1):release]
            return ("A" if np.nanmean(command) < 0 else "B"), int(release)
    if t["insertion"].min() > APPROACH_DISTANCE:
        return "C", None
    return "D", None


summary = {}
for method_dir in sorted(ROOT.iterdir()):
    traces = [dict(np.load(f)) for f in sorted(glob.glob(str(method_dir / "*.npz")))]
    assembled = [t for t in traces if t["stages"][:, 1].any()]
    failed = [t for t in traces if not t["stages"][:, 1].any()]
    labels = [classify(t) for t in failed]
    counts = {k: sum(l == k for l, _ in labels) for k in "ABCD"}
    release_steps = [s for l, s in labels if s is not None]
    # 최소 삽입 거리 시점의 프레임 기울기: 삽입 성공 vs 실패
    tilt_ok = [tilt_degrees(t["frame_quat"][int(np.argmin(t["insertion"]))]) for t in assembled]
    tilt_fail = [tilt_degrees(t["frame_quat"][int(np.argmin(t["insertion"]))]) for t in failed]
    summary[method_dir.name] = (len(traces), len(assembled), counts)
    print(f"{method_dir.name}: {len(traces)} ep, 삽입 {len(assembled)} ({100*len(assembled)/len(traces):.0f}%), "
          f"실패 {len(failed)} → A 스스로 놓침 {counts['A']}, B 미끄러짐 {counts['B']}, C 접근 실패 {counts['C']}, D 근접 후 실패 {counts['D']}")
    print(f"    떨어뜨린 시점 step 중앙값 {st.median(release_steps) if release_steps else float('nan'):.0f}, "
          f"최근접 시 프레임 기울기 중앙값: 삽입 성공 {st.median(tilt_ok):.1f}° / 실패 {st.median(tilt_fail):.1f}°")

# 그리퍼 명령 값 범위 확인 (부호 해석 점검)
sample = [dict(np.load(f)) for f in sorted(glob.glob(str(ROOT / "naive_async" / "*.npz")))[:20]]
values = np.concatenate([t["gripper_command"][1:] for t in sample])
print(f"그리퍼 명령 값 범위: min {np.nanmin(values):.2f}, max {np.nanmax(values):.2f}, 잡고 있을 때 평균 "
      f"{np.nanmean(np.concatenate([t['gripper_command'][1:][t['stages'][1:, 0].astype(bool)] for t in sample])):.2f}")

# 방법 간 유형 비율 차이 (naive 대비, 2 비율 z 검정)
base_n, _, base_counts = summary["naive_async"]
for method, (n, _, counts) in summary.items():
    if method == "naive_async":
        continue
    tests = []
    for k in "ABCD":
        p1, p2 = counts[k] / n, base_counts[k] / base_n
        pooled = (counts[k] + base_counts[k]) / (n + base_n)
        se = math.sqrt(pooled * (1 - pooled) * (1 / n + 1 / base_n)) or float("nan")
        tests.append(f"{k} {100*p1:.1f}% vs {100*p2:.1f}% (z={(p1-p2)/se:+.1f})")
    print(f"{method} vs naive (전체 에피소드 대비 비율): " + ", ".join(tests))
