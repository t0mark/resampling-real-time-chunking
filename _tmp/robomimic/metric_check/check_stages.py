"""단계 판정 자동 점검 (임시): 판정 함수와 독립적인 물리량으로 판정이 말이 되는지 확인."""
import glob
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "traces"
GRASP_OBJECT = {"nut_grasped": "nut", "frame_grasped": "frame", "tool_grasped": "tool"}
FOLLOW_WINDOW = 20
MIN_EEF_MOTION = 0.01


def rising_edges(flags):
    return np.flatnonzero(np.diff(flags.astype(int)) == 1) + 1


def follow_check(trace, stage_index, object_name):
    """잡기 판정 시점부터 FOLLOW_WINDOW step 동안 물체가 끝단을 따라가는지 (이동량 비, 방향 cos)."""
    eef, obj = trace["eef"], trace[object_name]
    end = min(stage_index + FOLLOW_WINDOW, len(eef) - 1)
    eef_move, obj_move = eef[end] - eef[stage_index], obj[end] - obj[stage_index]
    if np.linalg.norm(eef_move) < MIN_EEF_MOTION:
        return None
    ratio = np.linalg.norm(obj_move) / np.linalg.norm(eef_move)
    cosine = float(np.dot(eef_move, obj_move) / (np.linalg.norm(eef_move) * np.linalg.norm(obj_move) + 1e-9))
    return ratio, cosine


for task_dir in sorted(ROOT.iterdir()):
    files = sorted(glob.glob(str(task_dir / "*" / "*.npz")))
    traces = [dict(np.load(f)) for f in files]
    stage_names = [str(s) for s in traces[0]["stage_names"]]
    print(f"\n######## {task_dir.name}: 에피소드 {len(traces)}")

    for stage_position, stage in enumerate(stage_names):
        detected = [t for t in traces if t["stages"][:, stage_position].any()]
        edges = [len(rising_edges(t["stages"][:, stage_position])) for t in detected]
        line = f"[{stage}] 판정 {len(detected)} ep, ON 전환 횟수 중앙값 {st.median(edges) if edges else 0:.0f} (최대 {max(edges) if edges else 0})"

        # 잡기: 물체가 끝단을 따라가는지, 그리퍼가 닫혔는지
        if stage in GRASP_OBJECT:
            results, gripper_ratio, skipped = [], [], 0
            for t in detected:
                first = int(np.flatnonzero(t["stages"][:, stage_position])[0])
                check = follow_check(t, first, GRASP_OBJECT[stage])
                if check is None:
                    skipped += 1
                else:
                    results.append(check)
                gripper_ratio.append(t["gripper"][first] / t["gripper"][:first + 1].max())
            passed = sum(0.7 <= r <= 1.3 and c > 0.8 for r, c in results)
            line += (f"\n    따라가기 통과 {passed}/{len(results)} (끝단 정지로 판단 불가 {skipped}), 이동량 비 중앙값 "
                     f"{st.median([r for r, _ in results]):.2f}, cos 중앙값 {st.median([c for _, c in results]):.2f}"
                     f"\n    판정 시 그리퍼 간격 / 그때까지 최대 간격: 중앙값 {st.median(gripper_ratio):.2f} (1 미만 = 닫힘)")

        # 들기: 판정 후 10 step 동안 판정 유지
        if stage == "nut_lifted":
            keep = [t["stages"][first:first + 10, stage_position].mean()
                    for t in detected for first in [int(np.flatnonzero(t["stages"][:, stage_position])[0])]]
            line += f"\n    판정 후 10 step 유지율 중앙값 {st.median(keep):.2f}"

        # 삽입: 판정 후 끝까지 유지율, 프레임 이동량, 삽입 거리
        if stage == "frame_assembled":
            keep, move, distance = [], [], []
            for t in detected:
                first = int(np.flatnonzero(t["stages"][:, stage_position])[0])
                keep.append(t["stages"][first:, stage_position].mean())
                move.append(float(np.linalg.norm(t["frame"][-1] - t["frame"][first])))
                distance.append(float(t["insertion"][first]))
            line += (f"\n    판정 후 끝까지 유지율 중앙값 {st.median(keep):.2f} (90% 이상 유지 {sum(k >= 0.9 for k in keep)}/{len(keep)})"
                     f"\n    판정~끝 프레임 이동 중앙값 {100*st.median(move):.1f} cm, 판정 시 삽입 거리 중앙값 {100*st.median(distance):.1f} cm (기준 5 cm)")
        print(line)

    # 순서 점검
    order_violations = 0
    for t in traces:
        firsts = [int(np.flatnonzero(t["stages"][:, i])[0]) if t["stages"][:, i].any() else None for i in range(len(stage_names))]
        if firsts[0] is not None and firsts[1] is not None and firsts[1] < firsts[0]:
            order_violations += 1
    print(f"[순서] {stage_names[1]} 가 {stage_names[0]} 보다 먼저인 에피소드: {order_violations}")

    # Tool Hang: 삽입 실패 에피소드의 최소 삽입 거리 (근접 실패 vs 원거리)
    if "insertion" in traces[0]:
        assembled_position = stage_names.index("frame_assembled")
        for method in sorted({Path(f).parent.name for f in files}):
            method_traces = [dict(np.load(f)) for f in files if Path(f).parent.name == method]
            missed = [t for t in method_traces if not t["stages"][:, assembled_position].any()]
            min_distance = [100 * float(t["insertion"].min()) for t in missed]
            if min_distance:
                print(f"[삽입 실패] {method}: {len(missed)}/{len(method_traces)} ep, 최소 삽입 거리 중앙값 {st.median(min_distance):.1f} cm, "
                      f"5 cm 이내 접근 {sum(d < 5 for d in min_distance)}, 10 cm 이내 {sum(d < 10 for d in min_distance)}")
