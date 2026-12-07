"""논문용 PDF 그림 생성 (rs_rtc/ 에서 실행: python3 _tmp/paper/make_figures.py)."""
import sys
from pathlib import Path

import imageio.v3 as iio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
RENDER_DIR = PROJECT_ROOT / "results" / "render"
FIGURE_DIR = Path(__file__).resolve().parent / "figures"

DELAYS = [0, 1, 2, 4, 7]
METHOD_STYLES = {
    "naive_async": ("Naive async", "#9e9e9e", "o", 0.7),
    "bid_n64": ("BID ($N{=}64$)", "#b39ddb", "s", 0.7),
    "rtc_paper": ("RTC (GPU)", "#e65100", "^", 1.0),
    "rs_rtc_n64": ("RS-RTC (NPU, ours)", "#1565c0", "D", 1.0),
}
FIG3_EPISODE = 0
FIG3_STEPS = [50, 100, 150]
FIG2_SWITCH_INDEX = 3
VIDEO_FPS_PER_STEP = 3
# 영상 프레임 그림은 원본 해상도에 가깝게 저장
PNG_DPI = {"fig3_render_frames.pdf": 750}

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def figure_delay_sweep(summary):
    """Fig 1: 지연 d 에 따른 성공률 (95% CI), 전환 변화량, prefix 오차."""
    figure, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
    panels = (("success_pct", "Success rate (%)"), ("boundary_jump_px", "Switch jump (px)"),
              ("prefix_cost", "Prefix error"))
    for axis, (column, title) in zip(axes, panels):
        for method, (label, color, marker, alpha) in METHOD_STYLES.items():
            rows = summary[summary.method == method].set_index("delay").loc[DELAYS]
            if column == "success_pct":
                bounds = np.array([[float(v) for v in ci.strip("[]").split(",")] for ci in rows.success_ci_pct])
                axis.fill_between(DELAYS, bounds[:, 0], bounds[:, 1], color=color, alpha=0.12 * alpha, lw=0)
            axis.plot(DELAYS, rows[column], color=color, marker=marker, ms=4, lw=1.4 if alpha == 1.0 else 1.0,
                      alpha=alpha, label=label)
        axis.set_title(title)
        axis.set_xlabel("Inference delay $d$ (steps)")
        axis.set_xticks(DELAYS)
    axes[0].legend(loc="lower left", fontsize=7, frameon=False)
    return figure


def plan_steps(offset):
    """chunk 계획 인덱스 j 의 제어 스텝 (offset + j)."""
    return offset + np.arange(16)


def figure_switch_trajectory():
    """Fig 2: 같은 seed·같은 전환 시점의 이전 계획, 새 chunk, 실제 실행 (x, y 시계열)."""
    records = {method: np.load(RENDER_DIR / f"{method}_d4_ep{FIG3_EPISODE}.npz") for method in ("rtc_paper", "rs_rtc_n64")}
    figure, axes = plt.subplots(2, 2, figsize=(7.0, 3.6), sharex="col")
    for column, (method, record) in enumerate(records.items()):
        switch_step = int(record["switch_steps"][FIG2_SWITCH_INDEX])
        previous_steps = plan_steps(int(record["previous_plan_offsets"][FIG2_SWITCH_INDEX]))
        new_steps = plan_steps(int(record["new_plan_offsets"][FIG2_SWITCH_INDEX]))
        delay = int(record["delay"])
        window = np.arange(max(switch_step - 8, 0), min(switch_step + 8, len(record["executed_actions"])))
        for row, (coordinate, name) in enumerate(((0, "x"), (1, "y"))):
            axis = axes[row, column]
            axis.axvspan(switch_step - delay - 0.5, switch_step - 0.5, color="#ffb300", alpha=0.15, lw=0,
                         label="inference window" if row == 0 else None)
            axis.axvline(switch_step - 0.5, color="k", lw=0.8, ls=":")
            axis.plot(previous_steps, record["previous_plans"][FIG2_SWITCH_INDEX][:, coordinate], color="#757575",
                      ls="--", lw=1.2, label="previous chunk")
            if record["candidate_plans"].shape[1] > 0:
                for candidate in record["candidate_plans"][FIG2_SWITCH_INDEX][:, :, coordinate]:
                    axis.plot(new_steps, candidate, color="#ff9800", lw=0.4, alpha=0.15)
            axis.plot(new_steps, record["new_plans"][FIG2_SWITCH_INDEX][:, coordinate],
                      color=METHOD_STYLES[method][1], lw=1.6, label="new chunk")
            axis.plot(window, record["executed_actions"][window, coordinate], color="k", lw=0, marker=".", ms=3,
                      label="executed action")
            axis.set_xlim(window[0], window[-1])
            if column == 0:
                axis.set_ylabel(f"action {name} (px)")
            if row == 0:
                axis.set_title(METHOD_STYLES[method][0])
            else:
                axis.set_xlabel("control step")
    axes[0, 1].plot([], [], color="#ff9800", lw=1, alpha=0.6, label="64 candidates")
    axes[0, 1].legend(loc="best", fontsize=6.5, frameon=False)
    figure.tight_layout()
    return figure


def video_frame(video_path, step):
    """mp4 에서 제어 스텝 step 의 프레임 (마지막 프레임 이후면 마지막)."""
    frames = iio.imread(video_path, plugin="pyav")
    return frames[min(step * VIDEO_FPS_PER_STEP, len(frames) - 1)]


def block_coverages(record):
    """기록된 블록 자세마다 gym-pusht 와 같은 방식으로 목표 겹침 비율 (coverage) 을 계산."""
    import gymnasium
    import gym_pusht  # noqa: F401

    environment = gymnasium.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos")
    environment.reset(seed=int(record["env_seed"]))
    push_t = environment.unwrapped
    coverages = []
    for block_pose in record["block_poses"]:
        push_t.block.position = (float(block_pose[0]), float(block_pose[1]))
        push_t.block.angle = float(block_pose[2])
        coverages.append(push_t._get_coverage())
    environment.close()
    return np.array(coverages)


def hide_axis_frame(axis):
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(False)


def figure_render_frames():
    """Fig 3: 같은 seed 의 진행도 곡선 (목표 겹침 %) 과 같은 시각의 MuJoCo 프레임 (마지막 열: 에피소드 종료)."""
    episodes = [("rs_rtc_n64", f"rs_rtc_n64_d4_ep{FIG3_EPISODE}", "RS-RTC (NPU)\n$d{=}4$"),
                ("rtc_paper", f"rtc_paper_d4_ep{FIG3_EPISODE}", "RTC (GPU)\n$d{=}4$"),
                ("per_step", f"per_step_d0_ep{FIG3_EPISODE}", "No chunking\n$d{=}0$")]
    colors = {"rs_rtc_n64": METHOD_STYLES["rs_rtc_n64"][1], "rtc_paper": METHOD_STYLES["rtc_paper"][1],
              "per_step": "#616161"}
    column_count = len(FIG3_STEPS) + 1
    figure = plt.figure(figsize=(7.0, 5.4))
    curve_grid = figure.add_gridspec(1, 1, left=0.08, right=0.99, top=0.98, bottom=0.66)
    grid = figure.add_gridspec(len(episodes), column_count, wspace=0.02, hspace=0.03, left=0.08, right=1.0,
                               top=0.57, bottom=0.0)

    # 진행도 곡선 (목표 겹침 %) 과 프레임 시각 표시 (chunk 없음 곡선을 맨 뒤에 그림)
    curve_axis = figure.add_subplot(curve_grid[0, 0])
    for method, stem, label in reversed(episodes):
        record = np.load(RENDER_DIR / f"{stem}.npz")
        coverage_pct = 100 * block_coverages(record)
        seconds = np.arange(len(coverage_pct)) / 10
        success = bool(record["success"])
        curve_axis.plot(seconds, coverage_pct, color=colors[method], lw=1.4, label=label.replace("\n", ", "))
        curve_axis.plot(seconds[-1], coverage_pct[-1], color=colors[method], marker="*" if success else "X", ms=9)
    curve_axis.axhline(95, color="k", ls="--", lw=0.8)
    curve_axis.text(0.3, 96.5, "success (95%)", fontsize=7, va="bottom")
    for step in FIG3_STEPS:
        curve_axis.axvline(step / 10, color="k", ls=":", lw=0.7)
    curve_axis.set_xlabel("time (s)", labelpad=1)
    curve_axis.set_ylabel("goal coverage (%)")
    curve_axis.set_ylim(0, 105)
    curve_axis.set_xlim(0, 30.5)
    handles, labels = curve_axis.get_legend_handles_labels()
    curve_axis.legend(handles[::-1], labels[::-1], fontsize=7, frameon=False, loc="lower right")

    # 같은 시각의 프레임과 마지막 프레임 (각각 겹침 % 표시)
    for row, (method, stem, label) in enumerate(episodes, start=1):
        record = np.load(RENDER_DIR / f"{stem}.npz")
        coverage_pct = 100 * block_coverages(record)
        frames = iio.imread(RENDER_DIR / "mujoco" / f"{stem}.mp4", plugin="pyav")
        last_step = len(coverage_pct) - 1
        result = "success" if bool(record["success"]) else "fail"
        steps = FIG3_STEPS + [last_step]
        for column, step in enumerate(steps):
            axis = figure.add_subplot(grid[row - 1, column])
            frame_index = min(step * VIDEO_FPS_PER_STEP, len(frames) - 1) if column < len(FIG3_STEPS) else len(frames) - 1
            axis.imshow(frames[frame_index], interpolation="none")
            hide_axis_frame(axis)
            caption = f"{coverage_pct[min(step, last_step)]:.0f}%"
            if column == len(FIG3_STEPS):
                caption = f"end t={last_step / 10:.1f}s, {caption} ({result})"
            axis.text(0.98, 0.16, caption, transform=axis.transAxes, ha="right", va="bottom", fontsize=6.5,
                      color="white", bbox=dict(boxstyle="round,pad=0.2", fc=colors[method], ec="none", alpha=0.9))
            if row == 1:
                axis.set_title(f"t = {step / 10:.0f} s" if column < len(FIG3_STEPS) else "episode end", fontsize=8,
                               pad=2)
            if column == 0:
                axis.set_ylabel(label, fontsize=8, color=colors[method])
    return figure


def figure_latency_scaling(summary):
    """Fig 4: NPU particle 수 N 에 따른 chunk 생성 시간과 RTC (GPU) 생성 시간."""
    bench = pd.read_csv(METRICS_DIR / "bench_latency.csv")
    rtc_latency = summary[summary.method == "rtc_paper"].generation_p50_ms.mean()
    figure, axis = plt.subplots(figsize=(3.3, 2.3))
    axis.plot(bench.batch_size, bench.npu_sampling_p50_ms, color=METHOD_STYLES["rs_rtc_n64"][1], marker="D", ms=4,
              label="RS-RTC sampling (NPU)")
    axis.axhline(rtc_latency, color=METHOD_STYLES["rtc_paper"][1], ls="--", lw=1.2,
                 label=f"RTC (GPU H200), {rtc_latency:.0f} ms")
    axis.axvline(64, color="k", ls=":", lw=0.8)
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xticks(bench.batch_size)
    axis.set_xticklabels(bench.batch_size)
    axis.set_xlabel("Particles $N$")
    axis.set_ylabel("Chunk generation p50 (ms)")
    axis.legend(fontsize=7, frameon=False, loc="upper left")
    figure.tight_layout()
    return figure


EXECUTED_COLOR = "#37474f"
FROZEN_COLOR = "#ffb300"
DISCARDED_COLOR = "#b0bec5"
NAIVE_COLOR = "#c62828"
RTC_COLOR = METHOD_STYLES["rtc_paper"][1]
RS_RTC_COLOR = METHOD_STYLES["rs_rtc_n64"][1]
CONCEPT_EXECUTE_STEPS = 8
CONCEPT_DELAY = 4
CONCEPT_HORIZON = 16


def draw_timeline_band(axis):
    """위 띠: chunk k 실행 중 d 스텝 동안 chunk k+1 을 생성하고, 그동안 실행되는 행동이 확정 구간이 된다."""
    switch_step = CONCEPT_EXECUTE_STEPS
    frozen_start = switch_step - CONCEPT_DELAY
    bar_height = 0.55

    # chunk k: 실행 → 확정 구간 → 버려지는 뒷부분
    axis.add_patch(Rectangle((0, 2), frozen_start, bar_height, fc=EXECUTED_COLOR, ec="white"))
    axis.add_patch(Rectangle((frozen_start, 2), CONCEPT_DELAY, bar_height, fc=FROZEN_COLOR, ec="white"))
    axis.add_patch(Rectangle((switch_step, 2), CONCEPT_HORIZON - switch_step, bar_height, fc="white",
                             ec=DISCARDED_COLOR, ls="--"))
    axis.text(-0.3, 2 + bar_height / 2, "chunk $k$", ha="right", va="center", fontsize=7.5)
    axis.text((CONCEPT_HORIZON + switch_step) / 2, 2 + bar_height / 2, "planned, never executed", ha="center",
              va="center", fontsize=6.3, color="#78909c")

    # chunk k+1 생성 (d 스텝)
    axis.annotate("", xy=(switch_step, 1.45), xytext=(frozen_start, 1.45),
                  arrowprops=dict(arrowstyle="-|>", color="#ef6c00", lw=1.6))
    axis.text(frozen_start - 0.3, 1.45, "generating chunk $k{+}1$", ha="right", va="center", fontsize=7,
              color="#ef6c00")

    # chunk k+1: 앞 d 스텝은 이미 실행된 확정 구간과 같아야 하고, 전환 후 실행
    axis.add_patch(Rectangle((frozen_start, 0.35), CONCEPT_DELAY, bar_height, fc="white", ec=FROZEN_COLOR, lw=1.4,
                             hatch="////"))
    axis.add_patch(Rectangle((switch_step, 0.35), CONCEPT_EXECUTE_STEPS, bar_height, fc="#78909c", ec="white"))
    axis.text(frozen_start - 0.3, 0.35 + bar_height / 2, "chunk $k{+}1$", ha="right", va="center", fontsize=7.5)
    axis.text(switch_step + CONCEPT_EXECUTE_STEPS / 2, 0.35 + bar_height / 2, "executed next", ha="center",
              va="center", fontsize=6.3, color="white")

    # 전환 시점과 설명
    axis.plot([switch_step, switch_step], [0.1, 2.75], color="k", lw=0.8, ls=":")
    axis.text(switch_step, 2.85, "switch", ha="center", va="bottom", fontsize=6.5)
    axis.text(CONCEPT_HORIZON + 0.8, 1.45,
              "frozen prefix: the $d$ actions executed while chunk $k{+}1$ is generated.\n"
              "chunk $k{+}1$ must reproduce them, otherwise the action jumps at the switch.",
              ha="left", va="center", fontsize=6.8, color="#8d6e00")
    axis.set_xlim(-6.5, 40)
    axis.set_ylim(0, 3.2)
    axis.axis("off")


def concept_previous_path(steps):
    """이전 chunk 의 모식 2D 행동 경로."""
    steps = np.asarray(steps, dtype=float)
    return np.stack([steps * 1.0, 1.6 * np.sin(steps * 0.32)], axis=-1)


def concept_new_path(steps):
    """새 chunk 의 이상적 경로: 확정 구간까지는 이전 경로와 같고, 이후 새 관측에 따라 위로 꺾인다."""
    steps = np.asarray(steps, dtype=float)
    path = concept_previous_path(steps)
    bend = np.clip(steps - CONCEPT_EXECUTE_STEPS, 0, None)
    path[:, 1] += 0.06 * bend ** 2
    return path


def draw_concept_context(axis):
    """세 칸 공통: 실행된 행동, 확정 구간, 버려지는 이전 계획, 전환 지점."""
    executed_steps = np.arange(0, CONCEPT_EXECUTE_STEPS - CONCEPT_DELAY + 1)
    frozen_steps = np.arange(CONCEPT_EXECUTE_STEPS - CONCEPT_DELAY, CONCEPT_EXECUTE_STEPS + 1)
    discarded_steps = np.arange(CONCEPT_EXECUTE_STEPS, CONCEPT_HORIZON)
    axis.plot(*concept_previous_path(discarded_steps).T, color=DISCARDED_COLOR, lw=1.2, ls="--")
    axis.plot(*concept_previous_path(executed_steps).T, color=EXECUTED_COLOR, lw=2.2, solid_capstyle="round")
    axis.plot(*concept_previous_path(frozen_steps).T, color=FROZEN_COLOR, lw=5.5, alpha=0.9, solid_capstyle="round")
    axis.scatter(*concept_previous_path(frozen_steps[:-1]).T, s=10, color="#8d6e00", zorder=5)
    switch_point = concept_previous_path([CONCEPT_EXECUTE_STEPS])[0]
    axis.scatter(*switch_point, s=28, facecolor="white", edgecolor="k", lw=1.0, zorder=6)
    axis.set_xlim(-0.5, 17)
    axis.set_ylim(-3.4, 4.4)
    axis.set_aspect("equal")
    axis.axis("off")
    return switch_point


def draw_new_chunk(axis, path, color, line_width=2.0, alpha=1.0):
    """새 chunk: 확정 구간에 해당하는 앞부분은 점선, 전환 후 실행되는 부분은 실선."""
    frozen_count = CONCEPT_DELAY + 1
    axis.plot(*path[:frozen_count].T, color=color, lw=line_width * 0.7, ls=(0, (2, 1.5)), alpha=alpha)
    axis.plot(*path[frozen_count - 1:].T, color=color, lw=line_width, alpha=alpha, solid_capstyle="round")


def draw_concept_subtitle(axis, text, color):
    axis.text(0.0, 0.98, text, transform=axis.transAxes, ha="left", va="top", fontsize=6.6, color=color)


def draw_concept_badge(axis, text, color):
    axis.text(0.5, -0.04, text, transform=axis.transAxes, ha="center", va="top", fontsize=7, color="white",
              bbox=dict(boxstyle="round,pad=0.35", fc=color, ec="none"))


def draw_naive_panel(axis):
    """(a) 가이던스 없이 생성: 새 chunk 가 확정 구간과 어긋난 채 시작해 전환 시 행동이 튄다."""
    switch_point = draw_concept_context(axis)
    new_steps = np.arange(CONCEPT_EXECUTE_STEPS - CONCEPT_DELAY, CONCEPT_EXECUTE_STEPS - CONCEPT_DELAY + 13)
    naive_path = concept_new_path(new_steps) + np.array([0.4, -1.9])
    draw_new_chunk(axis, naive_path, NAIVE_COLOR)
    jump_target = naive_path[CONCEPT_DELAY]
    axis.annotate("", xy=jump_target, xytext=switch_point,
                  arrowprops=dict(arrowstyle="-|>", color=NAIVE_COLOR, lw=1.3, mutation_scale=9))
    axis.text(switch_point[0] + 0.9, (switch_point[1] + jump_target[1]) / 2, "jump", color=NAIVE_COLOR,
              fontsize=7.5, fontweight="bold", va="center")
    draw_concept_subtitle(axis, "new chunk ignores the frozen prefix\nand starts somewhere else", NAIVE_COLOR)
    axis.set_title("(a) Naive async: no guidance", fontsize=8, loc="left")
    draw_concept_badge(axis, "fast, but the action jumps at the switch", NAIVE_COLOR)


def draw_rtc_panel(axis):
    """(b) RTC: 역확산 step 마다 역전파 기울기로 x̂0 를 확정 구간 쪽으로 당긴다."""
    draw_concept_context(axis)
    new_steps = np.arange(CONCEPT_EXECUTE_STEPS - CONCEPT_DELAY, CONCEPT_EXECUTE_STEPS - CONCEPT_DELAY + 13)
    ideal_path = concept_new_path(new_steps)
    start_offset = np.array([0.4, -1.9])
    for fraction, alpha in ((1.0, 0.25), (0.6, 0.4), (0.3, 0.55)):
        draw_new_chunk(axis, ideal_path + fraction * start_offset, RTC_COLOR, line_width=1.0, alpha=alpha)
    for arrow_index in (1, 3, 6, 9):
        arrow_start = ideal_path[arrow_index] + 0.95 * start_offset
        arrow_end = ideal_path[arrow_index] + 0.4 * start_offset
        axis.annotate("", xy=arrow_end, xytext=arrow_start,
                      arrowprops=dict(arrowstyle="-|>", color=RTC_COLOR, lw=1.0, mutation_scale=7))
    draw_new_chunk(axis, ideal_path, RTC_COLOR, line_width=2.2)
    draw_concept_subtitle(axis, "backprop gradient pulls one sample\ntoward the frozen prefix at every step", RTC_COLOR)
    axis.set_title("(b) RTC: backprop guidance", fontsize=8, loc="left")
    draw_concept_badge(axis, "smooth, but needs backprop  →  GPU only", RTC_COLOR)


def draw_rs_rtc_panel(axis):
    """(c) RS-RTC: 후보 N 개를 함께 생성하고, 확정 구간과 맞는 후보만 복제해 남긴다."""
    draw_concept_context(axis)
    new_steps = np.arange(CONCEPT_EXECUTE_STEPS - CONCEPT_DELAY, CONCEPT_EXECUTE_STEPS - CONCEPT_DELAY + 13)
    ideal_path = concept_new_path(new_steps)
    random_generator = np.random.default_rng(7)
    offsets = random_generator.normal(0, 1.0, size=(14, 2)) * np.array([0.35, 1.0])
    distances = np.linalg.norm(offsets, axis=1)
    for offset, distance in sorted(zip(offsets, distances), key=lambda pair: -pair[1]):
        kept = distance < 0.45
        draw_new_chunk(axis, ideal_path + offset, RS_RTC_COLOR if kept else "#9e9e9e", line_width=1.0,
                       alpha=0.75 if kept else 0.3)
    draw_new_chunk(axis, ideal_path, RS_RTC_COLOR, line_width=2.2)
    draw_concept_subtitle(axis, "$N$ candidates in one batch; those matching\nthe prefix are copied, the rest dropped", RS_RTC_COLOR)
    axis.set_title("(c) RS-RTC (ours): resampling", fontsize=8, loc="left")
    draw_concept_badge(axis, "smooth, forward passes only  →  runs on NPU", RS_RTC_COLOR)


def figure_method_overview():
    """Fig 0: 방법 개념도 (위: 비동기 실행과 확정 구간, 아래: 같은 상황에서 세 방법의 새 chunk)."""
    figure = plt.figure(figsize=(7.0, 3.5))
    band_grid = figure.add_gridspec(1, 1, left=0.02, right=0.98, top=0.99, bottom=0.70)
    panel_grid = figure.add_gridspec(1, 3, left=0.01, right=0.99, top=0.67, bottom=0.04, wspace=0.06)
    draw_timeline_band(figure.add_subplot(band_grid[0, 0]))
    for column, draw_panel in enumerate((draw_naive_panel, draw_rtc_panel, draw_rs_rtc_panel)):
        draw_panel(figure.add_subplot(panel_grid[0, column]))

    # 세 칸 공통 범례
    legend_handles = [plt.Line2D([], [], color=EXECUTED_COLOR, lw=2.2, label="executed"),
                      plt.Line2D([], [], color=FROZEN_COLOR, lw=5, label="frozen prefix"),
                      plt.Line2D([], [], color=DISCARDED_COLOR, lw=1.2, ls="--", label="old plan (discarded)"),
                      plt.Line2D([], [], color="#616161", lw=1.4, ls=(0, (2, 1.5)), label="new chunk over prefix"),
                      plt.Line2D([], [], color="#616161", lw=2.0, label="new chunk, executed after switch"),
                      plt.Line2D([], [], color="white", marker="o", markeredgecolor="k", label="switch")]
    figure.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.695), ncol=6, fontsize=6.3,
                  frameon=False, handlelength=2.0, columnspacing=1.0)
    return figure


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(METRICS_DIR / "summary_main500.csv")
    figure_builders = (("fig0_method_overview.pdf", figure_method_overview),
                       ("fig1_delay_sweep.pdf", lambda: figure_delay_sweep(summary)),
                       ("fig2_switch_trajectory.pdf", figure_switch_trajectory),
                       ("fig3_render_frames.pdf", figure_render_frames),
                       ("fig4_latency_scaling.pdf", lambda: figure_latency_scaling(summary)))

    # 인자로 그림 이름 일부를 주면 해당 그림만 생성 (예: fig0)
    selected_names = sys.argv[1:]
    for file_name, builder in figure_builders:
        if selected_names and not any(name in file_name for name in selected_names):
            continue
        figure = builder()
        figure.savefig(FIGURE_DIR / file_name, bbox_inches="tight", dpi=200)
        figure.savefig(FIGURE_DIR / file_name.replace(".pdf", ".png"), bbox_inches="tight", dpi=PNG_DPI.get(file_name, 200))
        plt.close(figure)
        print(f"저장: {FIGURE_DIR / file_name}")


if __name__ == "__main__":
    main()
