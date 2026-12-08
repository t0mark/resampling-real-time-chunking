# 작업 히스토리

## 2026-11-19 GPU 비교군(RTC VJP) 평가

- 환경: H200 × 8, GPU 0~3 사용 (사용자 허용), 4·5 타 사용자, 6·7 미사용
- `docker compose -f docker/gpu/docker-compose.yml build/up` → 이미지 t0mark251/rs_rtc_gpu, 컨테이너 airlab_hw_rtc_gpu
- `pip install -e` 후 pytest: test_ddim.py 가 diffusers 필요 → 컨테이너 내 diffusers==0.35.2 설치 → 6 passed
  - Dockerfile 에 diffusers==0.35.2 반영 (재빌드는 안 함)
- 동작 확인: d=4, 2 ep → 정상 (에피소드당 ~11 s, 생성 p50 ~288 ms)
- 본 실행: configs/eval_gpu.yaml (50 ep, seed 100000~), 지연별 GPU 분할
  - GPU0: d=0,7 / GPU1: d=1 / GPU2: d=2 / GPU3: d=4
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<id>` 로 docker exec
  - 조합마다 generator 재초기화 → 병렬 분할해도 순차 실행과 동일 결과
- 결과: results/metrics/eval_async/rtc_vjp_d{0,1,2,4,7}.csv
- 완료 (4개 프로세스 모두 exit 0, d=7 은 GPU0 에서 d=0 다음 순서로 ~17:59 종료)
- 집계: summarize_results.py --methods rtc_vjp --name rtc_vjp_gpu → results/metrics/summary_rtc_vjp_gpu.csv

| d | SR % [95% CI] | max reward | 경계 변화량 px | 내부 변화량 px | 비율 | 생성 p50 ms |
|---|---|---|---|---|---|---|
| 0 | 68.0 [54.2, 79.2] | 0.960 | 9.91 | 9.19 | 1.08 | 279.0 |
| 1 | 72.0 [58.3, 82.5] | 0.970 | 13.12 | 9.24 | 1.42 | 286.6 |
| 2 | 58.0 [44.2, 70.6] | 0.981 | 16.73 | 9.38 | 1.78 | 286.3 |
| 4 | 66.0 [52.2, 77.6] | 0.994 | 21.10 | 9.57 | 2.21 | 298.3 |
| 7 | 46.0 [33.0, 59.6] | 0.949 | 33.15 | 9.13 | 3.63 | 275.0 |

## 2026-11-19 GPU.md 요청: β 선택 + RTC 재실행

- 코드 변경(OMP 스레드 제한, prefix_cost, metrics_subdir, sweep_beta.yaml)은 이미 워크스페이스에 반영돼 있었다 (git 명령 사용 안 함)
- pytest 6 passed
- β sweep (검증 seed 200000~, d=4, 50 ep): GPU0 b5→b80 순차, GPU1 b10, GPU2 b20, GPU3 b40 병렬
- β sweep 결과 (d=4, seed 200000~, NaN 없음): b5 76% / b10 54% / b20 62% / b40 50% / b80 28% (b80 전환 197 px, prefix 1.42 → 발산)
  - summarize_results.py 는 eval_async 만 읽으므로 sweep_beta_val 은 pandas 로 직접 집계 (코드 수정 금지)
  - 선택 β=5 (최고 SR) → eval_gpu.yaml 변경 없음
- 본 실행: GPU0 단독, 프로세스 1개 순차 (d=0,1,2,4,7)
- 본 실행 완료 (exit 0, 18:50~19:26). 품질 지표 이전과 동일, 단독 p50 293.6~298.4 ms
- summary_rtc_vjp_gpu.csv 재생성, RESULT.md 갱신 (β 선택 표, 본 실행 표, 측정 조건, d=0 설명 정정)
- 커밋·push 는 CLAUDE.md 규칙(git 사용 금지)으로 하지 않음 → 사용자에게 대상 안내
- 결과 파일 소유자가 root (컨테이너에서 생성)

## 2026-11-19 GPU.md 2차: rtc_paper β 선택 + 본 실행

- RtcPaperSampler, eval_gpu.py rtc_paper type, config 추가 반영 확인 (git 사용 안 함), pytest 6 passed
- β sweep: GPU0 b5 / GPU1 b10 / GPU2 b20 / GPU3 b50 병렬
- β sweep 결과 (d=4, NaN 없음): b5 64% / b10 58% / b20 60% / b50 52%, prefix 0.0079/0.0086/0.0062/0.0048
  - 선택 β=5 (최고 SR) → eval_gpu.yaml rtc_paper 변경 없음
- 본 실행: GPU0 단독, --methods rtc_paper, 순차
- 본 실행 완료 (exit 0, ~19:55~20:29). SR d0/1/2/4/7 = 76/70/82/70/48 %, p50 280.6~290.8 ms, NaN 없음
- summary_rtc_gpu.csv 생성, RESULT.md 재구성 (rtc_paper 섹션 추가, rtc_vjp 는 "기존 이식(고정 가중치)" 로 이름 변경)
- 커밋·push 는 하지 않음 (CLAUDE.md git 금지)

## 2026-11-20 GPU.md 3차: rtc_paper 렌더 기록

- render.yaml, eval_gpu.py --render 반영 확인, pytest 6 passed
- results/render/ 에 기존 rs_rtc_n64 npz·mujoco/ 있음 (NPU 쪽, 덮어쓰지 않음)
- 실행: GPU0, configs/render.yaml --methods rtc_paper --render → exit 0, ~1분
  - npz 10개 (rtc_paper_d4_ep0~9.npz), 후보 0 개 (batch 1), 요약 SR 60 %, 전환 18.40 px
- 확인: render CSV 와 eval_async/rtc_paper_d4.csv 앞 10 ep 의 env_seed·success·max_reward·steps·전환/내부 변화량·prefix 오차 모두 동일
- 에러 없음. 커밋·push 는 하지 않음 (CLAUDE.md git 금지)

## 2026-11-20 (NPU) 500 에피소드 본 실행
- 렌더: per_step d0 기록·영상 10개, RTC(GPU 커밋 a6ab177 npz) 영상 10개 완료. 결과 파일만 checkout (history.md 충돌로 merge 안 함)
- 논문용 공식성: LeRobot PushT 평가(500 ep, 성공률 + 평균 최대 보상)에 맞춰 eval_npu/eval_gpu episodes 50 → 500
- NPU 16 프로세스 병렬 (naive/bid/rs_rtc × d5 + per_step, NPU 0~15), eval_async 덮어씀
- GPU.md 4차 요청: rtc_paper 500 ep (지연별 GPU 1장)
- NPU 500 ep 16개 완료 (03:51~05:00). summary_main_npu500.csv. SR 은 naive/BID/RS-RTC 동급 (d4 67.2/63.8/65.0), 전환 변화량·prefix 오차는 RS-RTC 최소, per_step 15.8%
- GPU 커밋 6123aaf ff 병합: rtc_paper 500 ep, 앞 50 ep 이전과 동일. summary_main500.csv (전 방법). RTC vs RS-RTC SR 동급, 전환·prefix 오차 RS-RTC 가 모든 d 에서 작음, 생성 287 vs 110 ms
- 논문 표·그림: _tmp/paper/ (make_tables.py → tables/tab1~3.tex, make_figures.py → figures/fig1~4 pdf+png). 컨테이너에 matplotlib 3.10.9 pip 설치 (Dockerfile 미반영)
- fig3 원본 해상도 (interpolation none, png 750dpi), 표 tex → standalone pdflatex → pdf/png (300dpi). 컨테이너에 texlive-latex-base/recommended/extra, fonts-recommended, poppler-utils apt 설치 (Dockerfile 미반영)
- fig3 재구성: 상단 목표 겹침(coverage, gym-pusht _get_coverage 재계산) 시계열 + 같은 시각(5/10/15 s) 프레임 + 종료 프레임 (실제 종료 시각·겹침·성공 표시)
- fig0_method_overview 초안 (matplotlib 도식). make_figures.py 인자로 그림 선택 생성 (예: fig0)
- fig0 재작성: 위 시간축 띠(확정 구간 정의) + 아래 같은 2D 경로 위 (a) naive 튐 (b) RTC 역전파 당김 (c) RS-RTC 후보 중 맞는 것 복제

## 2026-11-25 TODO.md 3장: 확정 구간 전용 일관성 지표 추가
- async_executor.py: executed_prefix_cost (index o … o+d−1, 생성 중 이전 chunk 로 실행되는 d 스텝의 정규화 공간 제곱오차 평균, d=0 은 미기록) → 에피소드 CSV mean_executed_prefix_cost
  - TODO 3장 1번("앞쪽 frozen_count = o+d 스텝")과 표·d=0 규칙("j ≤ d, d=0 은 –")이 달라 후자를 따름 (index 0 = t_c−1 행동 제외)
- summarize_results.py: executed_prefix_cost, executed_prefix_cost_ci (95% CI 반폭) 추가
- render.yaml: naive_async 추가 (d=4 렌더 기록용)
- pytest 6 passed. smoke (2 ep, d 0/4, naive_async·rs_rtc_n64, NPU0) → results/metrics/smoke_executed_prefix/ (본 결과와 분리), naive d4 기존 값 재현
- 서브 에이전트로 코드·실험 설계 타당성 검증 진행
- 검증 반영: 에피소드 통계 반올림 4 → 6자리 (executed_prefix_cost 유효숫자 부족). pytest 통과
- 본 재실행 (NPU) 시작 10:08: _tmp/rerun/run_npu.sh, naive_async/bid_n64/rs_rtc_n64 × d0,1,2,4,7 × 500 ep (NPU 0~14) + naive_async d4 렌더 (NPU 15)
  - 기존 eval_async 백업: _tmp/rerun/eval_async_prev/ (비교용), 로그: _tmp/rerun/logs/
  - GPU (rtc_paper, rs_rtc_n64_gpu) 는 이 서버에 GPU 없음 → 미실행
- NPU 재실행 완료 10:39 (에러 없음). 15 조합 × 500 ep, naive d4 렌더 npz 10개. 기존 CSV 와 성공·보상·스텝·전환/내부 변화량 에피소드 단위 완전 동일 → 표 교체 불필요, executed_prefix_cost 만 추가됨

## 2026-11-25 BID η=0.5 재실험 (NPU)
- 목적: BID(η=0)와 RS-RTC(η=0.5)의 η 차이를 없애고 비교
- configs/eval_npu.yaml 에 bid_n64_eta05 (type bid, particles 64, eta 0.5) 추가. 기존 bid_n64 결과 유지
- 실행: _tmp/bid_eta05/run_npu.sh (d0,1,2,4,7 × 500 ep, NPU 0~4, 컨테이너 airlab_hw_rtc), 로그 _tmp/bid_eta05/logs/
- 결과: results/metrics/eval_async/bid_n64_eta05_d{d}.csv
- 완료 13:27~13:58, 에러 없음. 5 조합 × 500 ep
- 결과: BID η=0.5 는 BID η=0 과 거의 동일 (SR d0/1/2/4/7 = 76.6/75.2/72.8/63.8/37.8 %). η 맞춰도 RS-RTC 우위 크기 유사 (prefix·전환 2~8 % 작음, d=7 에서 t≈3.4 / 2.6), SR 차이 없음

## 2026-11-25 BID vs RS-RTC 원인 진단 (개루프)
- _tmp/rs_diag/diag_openloop.py: rs64 로 폐루프 주행, chunk 마다 같은 (관측, 목표, seed) 로 bid64/rs64/rs64_const/rs64_ess08/rs64_l3000/bid16/rs16 생성
- 실행: run_all.sh (d1,2,4,7 × 100 ep, NPU 0~15, ~10분), 집계 analyze.py, 결과 out/chunks_d*_s*.csv
- 결과
  - resampling 0회 chunk (69~88 %) 는 bid64 와 출력 완전 동일 (100 %)
  - rs64 resampling 은 후반 step 편중. λ 일정 → 초반(0~1) 집중되나 이득 감소 (+3.6~5 % vs rs64 +6~9 %)
  - 같은 chunk 대응 비교: rs64 가 bid64 대비 가중 cost 6~9 %, 실행 구간 오차 7~9 % 작음 (t 5~9, 모든 d 유의). resampling 일어난 chunk 만 보면 9~14 %
  - ess 0.8 / λ3000: rs64 보다 0.5~3 %p 추가 개선 (개루프)
  - N=16: bid16 은 bid64 보다 5~10 % 나쁨, rs16 이득 4~5 % 로 N=64 보다 작음 (N 작을수록 격차 커진다는 가설 기각)

## 2026-11-25 개선안 A/B/C 개루프 진단
- _tmp/rs_diag/diag_improve.py (ImprovedRsRtcSampler: A 적응형 tempering, B Ensemble Kalman move, C replacement), run_improve.sh, analyze_improve.py, 결과 out_improve/
- d1,2,4,7 × 100 ep, NPU 0~15, 15:44~15:54, 에러 없음
- bid64 대비 (가중 cost / 경계 변화량): rs64 −6~9 % / −1~3 %, A −8~10 % / −3~4 %, B −12~13 % / −3~5 %, B×10 −26~30 % / −9~12 %, AB −13~15 % / −5~6 %, C −22~100 % / −4~17 % (C 는 확정 구간 강제 치환이라 cost 는 자명하게 작아짐)
- 내부 변화량은 모든 변형에서 변화 거의 없음 (±1 %)
- 다음: 폐루프에서 성공률 확인 필요 (B×10, C)

## 2026-11-25 개선안 폐루프 (200 ep, d4·d7)
- _tmp/rs_diag/eval_closed.py, run_closed.sh, analyze_closed.py, 결과 closed/. NPU 0~11, 15:55~16:09, 에러 없음
- bid_n64_eta05 앞 200 ep 대비 대응 비교
  - B_kalman100: 경계 d4 19.76→14.74 px (−25 %, t −11), d7 31.65→23.51 (−26 %, t −11), 일관성 −61 %/−62 %, 성공률 64.0/40.0 (bid 66.5/40.5, CI 겹침), 내부 변화량 동일, 생성 +2 ms
  - 강도 증가에 따라 경계·일관성 단조 개선 (×3 → ×100), 성공률 유의 변화 없음
  - C_replace: 경계 −2.1/−6.4 px, d4 성공률 60.5
  - rs64: bid 대비 차이 없음 (폐루프 200 ep)
- ×300, ×1000 추가 (run_closed2.sh, 16:11~16:24, 에러 없음)
  - ×300: 경계 13.02/21.46 px, 성공률 57.5/38.5, 내부 9.73/9.96
  - ×1000: 경계 12.05/20.74 px, 성공률 47.0 (d4, BID CI 밖)/35.5, 내부 10.03/10.95 (증가)
  - 결론: ×100 이 성공률 유지 상한. ×300 부터 성공률 하락·내부 변화량 증가

## 2026-11-25 Kalman move 본 코드 반영 + 본 실험
- src/rs_rtc/samplers/rs_rtc.py: kalman_move, kalman_scale 옵션 (기본 꺼짐), kalman_move_samples 추가
- src/rs_rtc/samplers/ddim.py: clip_clean_sample 분리
- scripts/eval_npu.py: kalman_move, kalman_scale 전달 (설정에 없으면 기본값)
- configs/eval_npu.yaml: rs_rtc_kf_n64 (kalman_scale 100) 추가
- pytest 6 passed, d4 3 ep 가 _tmp 진단 B_kalman100 과 에피소드 단위 동일
- 본 실행: _tmp/kf_main/run_npu.sh (d0,1,2,4,7 × 500 ep, NPU 0~4), 로그 _tmp/kf_main/logs/
- 본 실행 완료 (16:28~17:00, 에러 없음). rs_rtc_kf_n64 500 ep
  - 경계 불연속 (px) d0/1/2/4/7 = 9.29/10.01/11.19/14.82/23.47 (RTC 10.02/12.77/15.96/21.72/32.70, 모든 d 에서 유의하게 작음)
  - 성공률 70.0/68.8/65.8/61.4/38.6 → d0~2 에서 rs_rtc_n64·RTC 보다 낮음 (d2: 65.8 [62,70] vs RTC 76.0 [72,80], CI 안 겹침). d4·d7 은 동급
  - 생성 p50 114~115 ms (+5 ms)

## 2026-11-25 평가 코드 리팩터링 (프로세서 기준 → 로직/실행 장치 분리)
- 추가: src/rs_rtc/backends.py (CpuDenoiser, TorchDenoiser, NpuDenoiserRuntime, build_denoiser; rebel 은 NPU 일 때만 import), src/rs_rtc/samplers/factory.py (build_sampler), scripts/eval_async.py (--backend npu|cuda|cpu, --device-index), configs/eval_async.yaml (eval_npu + eval_gpu 방법 통합, 방법별 backend)
- 삭제: scripts/eval_npu.py, scripts/eval_gpu.py, configs/eval_npu.yaml, configs/eval_gpu.yaml, src/rs_rtc/npu/runtime.py
- 수정: render/sweep_lambda/sweep_beta.yaml (backend, device_index), eval_sync.py·bench_latency.py import, evaluation.py 주석, README, docker/gpu compose 주석, TODO 경로, _tmp/rs_diag import
- CUDA Graph 는 cuda backend 에서만 사용 (이전 eval_gpu --device cpu 에서 rtc_paper 가 실패하던 문제)
- 검증: pytest 6 passed. naive_async/bid_n64/rs_rtc_kf_n64 d4 3 ep 가 기존 결과와 생성 시간 외 전부 동일. rtc_paper NPU 지정 시 시작 에러. rtc_paper·rs_rtc_n64_gpu CPU 1 ep 정상 동작 (GPU 결과와는 수치 차이로 궤적 다름, GPU 실행은 이 서버에서 확인 불가)
- 검증 출력: _tmp/refactor_check/

## 2026-11-28 robomimic 벤치마크 추가 (NPU)
- 다운로드: scripts/download_robomimic.sh → assets/robomimic/{checkpoints/{square_ph,tool_hang_ph}.ckpt, datasets/{task}/ph/low_dim_abs.hdf5}
- 신규: src/rs_rtc/policies/pretrained_robomimic.py (DP ckpt EMA 로드, strict OK, 65.9M), src/rs_rtc/envs/robomimic_env.py (env_args 로 robosuite 직접 생성, rot6d→axis-angle),
  configs/eval_sync_robomimic.yaml, configs/eval_async_robomimic.yaml
- 수정: evaluation.py (load_task_policy, build_environment, 결과 폴더 eval_async_{task}), eval_async.py/eval_sync.py (--task),
  backends.build_denoiser(model_name) → {task}_unet_b{N}.rbln, factory (policy.name), async_executor (observation_history tuple), pretrained.py (name=pusht)
- 컨테이너 의존성 (Dockerfile 미반영):
  - 시스템 python: robosuite 1.4.1, mujoco 3.17→3.8.0 (3.17 은 robosuite 1.4.1 joint assert 오류, 3.8.0 은 PushT 렌더 도구도 정상), h5py dill omegaconf numba, apt unzip
  - 공식 환경 venv /opt/venv_robosuite12 (--system-site-packages): numpy 1.23.5, cython<3, mujoco-py 2.1.2.14, robosuite cheng-chi@277ab95 (--no-deps),
    /root/.mujoco/mujoco210, apt libosmesa6-dev libgl1-mesa-dev libglew-dev patchelf, LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin
    py3.10 호환 패치 2줄: collections.Iterable → collections.abc.Iterable (multi_table_arena.py, placement_samplers.py)
  - robomimic 0.3.0 은 mujoco_py 강제 import 라 제거 (env 생성은 직접 구현)
- 동기 재현 (NPU, 50 ep, seed 4300000~):
  | env | Square DDIM10 | Square 100step η1 | ToolHang DDIM10 | ToolHang 100step η1 | ToolHang 100step η0 |
  | robosuite 1.4.1 | 94 | - | 56 | 66 | 62 |
  | 공식 1.2 포크 | 98 | 98 | 58 | 68 | - |
  공식 수치: square 1.000, tool_hang 0.818 (ckpt 이름, 학습 중 최고값)
- 비동기 스모크 (1.4.1, square d=4, 3ep): 4 방법 모두 동작
- 본 실험 (공식 1.2 venv, 200 ep, _tmp/robomimic/run_main.sh, 분석 _tmp/robomimic/analyze_main.py)
  - Square: 성공률 대부분 88~96 동급, d=7 에서 naive 78.5 vs 가이던스 88~91.5 (t=-3.2). jump: RS < BID (d0~2, t≈-3)
  - Tool Hang: naive 가 d≤4 최고 (57~58.5) vs BID/RS 44~51. d=7 naive 41 vs RS 48.5
  - 일관성 (executed prefix cost): RS 가 BID 의 30~70 %
- η 분리 (tool_hang, naive_async_eta05·bid_n64 를 eval_async_robomimic.yaml 에 추가, _tmp/robomimic/run_eta.sh)
  - d=0: naive η0 57.0 / η0.5 58.0, BID η0 49.0 / η0.5 49.5 → η 무관, 이전 chunk 맞추기 자체가 성공률 하락
  - d=4: naive η0 58.5 / η0.5 47.5, BID η0 43.5 / η0.5 45.0
- 원인 진단 (tool_hang, shard 병렬, _tmp/robomimic/diag_frozen.py·diag_lambda.py)
  - d=0 확정 구간만: BID 59.0 / RS 55.5 vs naive 57.0 → 완전 회복 (미실행 구간 맞추기가 원인)
  - d=4 400ep: naive 53.8, BID soft 43.8 → frozen 51.0 (+7.2, t=2.3), RS λ1000 soft 46.1 → frozen 47.4
  - λ 스윕 (frozen, d=4, 400ep): λ30 49.0, λ100 45.5, λ300 46.2, λ1000 47.4 → λ 무관 (RS 고유 원인 가설 기각)
  - 공식 1.2 환경에서 MujocoException (QACC NaN) 2 회 → robomimic_env 에서 실패 처리로 수정
- 소스: frozen_only 옵션 (build_prefix_weights, AsyncChunkExecutor, evaluate_combination, eval_async method_config)
- 확정 구간만 본 실험 (200ep, 4 shard 병렬, 병합: _tmp/robomimic/merge_frozen.py → results/metrics/eval_async_{task}/*_frozen_d*.csv)
  - 주의: 첫 실행에서 두 task 가 같은 shard 폴더에 써서 덮어씀 → tool_hang 이 최종본임을 로그 저장 시각으로 확인, square 재실행 (out_{task}/)
  - tool_hang: d=0 frozen 회복 (BID 57.5, RS 56.0 vs naive 57.0), d=1~4 는 naive 대비 −3~−10 (대부분 비유의), d=7 RS frozen 50.0 vs naive 41.0 (t=2.0)
  - square: 전 방법 동급, d=7 가이던스 88~91.5 vs naive 78.5 (t≈3.5), frozen/soft 차이 없음
  - 연속성: frozen 은 soft 보다 jump 약간 큼 (미실행 구간 맞추기가 경계 매끄러움에 기여), 일관성(exec)은 거의 동일
- 지표 검증 (임시 폴더 _tmp/robomimic/metric_check/, 소스 변경은 되돌림, 사용자 지시: 검증 전 지표는 임시 폴더에서)
  - diag_env.py (끝단 위치는 sim.data.site_xpos 직접 읽기 → 본 실험과 에피소드 결과 완전 일치), stages.py (robosuite 공식 판정), perturb_env.py (경계 2cm 점프, 그리퍼 5 step 지연)
  - 1단계: 공식 성공 ↔ 마지막 단계 불일치 0/1200, 영상 20개 videos/ (사용자 육안 확인 대기)
  - 2단계 재현성: seed 0↔1 차이 t ≤ 1.3 (단계 도달률 naive 동일)
  - 3단계 민감도: 점프 주입 → jerk +37~57% (t=18~26), 성공률 변화 없음 (93→90, 57→60) / 그리퍼 지연 → 첫 잡기 step 지연, 단계 도달·성공률 하락
  - 4단계 관련성: jerk 무관 (tool_hang t=0.0), LDLJ 는 에피소드 길이 교란 (실패 = 최대 step), 멈춤은 약한 관련 + 점프에도 반응 (불확실)
  - 원인 국소화: tool_hang 에서 BID·RS 의 추가 실패는 전부 프레임 삽입 단계 (삽입 도달 naive 74 / BID 60 / RS 62 %, 삽입 후 성공은 75~78 % 로 동일)
- 단계 판정 자동 점검 (영상 대신, _tmp/robomimic/metric_check/trace_env.py·run_trace.py·check_stages.py, 3 방법 × 60 ep × 2 task, d=4)
  - 잡기: 판정 후 물체가 끝단을 따라감 (square 178/179, frame 180/180, tool 115/115, cos 1.00), 판정 시 그리퍼 닫힘 (간격비 0.34~0.39)
  - 들기: 10 step 유지율 1.00 / 삽입: 판정 후 끝까지 유지 111/112, 이후 프레임 이동 0.9 cm / 순서 위반 0
  - 삽입 실패 에피소드: 최소 삽입 거리 중앙값 9~11 cm (근접 실패 아님)
    프레임 최고→최종 높이 하락: naive 2.5 / BID 3.7 / RS 24.3 cm (RS 는 프레임을 떨어뜨리는 경우 많음, 표본 작음)
- Tool Hang 삽입 실패 유형 (traces2, 3 방법 × 200 ep, d=4, analyze_transport.py)
  - 삽입 도달: naive 74 / BID 60 / RS 62 %
  - 실패 유형 (전체 대비 %): A 스스로 놓침 1.0/3.0/3.5, B 미끄러짐(닫기 유지) 4.5/10.5/9.0 (BID z=2.3, RS z=1.8), C 접근 실패 14.5/20.5/16.0, D 근접 후 실패 6.0/6.5/10.0
  - 추가 실패가 한 유형에 몰리지 않고 분산 (B 가 가장 일관된 증가). 최근접 시 기울기 지표는 떨어진 뒤 시점이 잡혀 해석 불가
  - 분류 기준 (떨어짐 5 cm, 접근 10 cm, 명령 부호) 은 미검증 휴리스틱
- 2번 방향: 지연별 설정 선택 (검증 seed, configs/sweep_by_delay_val.yaml·sweep_by_delay_robomimic_val.yaml, evaluation.py metrics_subdir {task} 치환 추가)
  - 후보: naive / RS frozen λ100 / RS frozen λ1000 / RS soft λ1000, 3 과제 × 5 지연 × 200 ep, 결과 results/metrics/sweep_by_delay_val*/
  - 사전 규칙 (최고와 |t|<2 면 단순한 것) → 15 조합 모두 naive 선택 (가이던스가 유의하게 나은 조합 없음)
  - 경향: d=7 에서 가이던스가 세 과제 모두 +2~9 %p (개별 t ≈ −1.0~−1.6), soft 는 tool_hang d=0 에서 유의하게 나쁨 (t=−3.1)
- RS-RTC vs BID (검증 seed, BID 2종 추가: bid_n64_eta05, bid_n64_eta05_frozen, compare_with_bid.py, 규칙 사전 고정)
  - 확정 구간만 λ1000 vs BID 확정: 모든 d 에서 유의한 우위 없음 (d=7 3과제 합산 +3.3%p t=1.6), square d=4 는 BID 가 유의하게 나음 (t=−2.3)
  - λ100: 우위 없음 (square d=4 t=−2.6) / 기존 가중치: d=0 에서 RS 가 나쁨 (합산 −4.2%p t=−2.0)
  - 사전 기준상 확증 실험 대상 없음
- 다중 모드 과제 3개 (임시 폴더 _tmp/multimodal/, 사용자 지시)
  - 자산: DP 체크포인트 block_pushing·kitchen·transport_ph, DP 소스 tarball (환경 코드), kitchen 초기 상태, transport 데이터셋
  - venv_robosuite12 추가 설치: gym 0.21 (setuptools 65.5, wheel 0.38.4, --no-build-isolation), pybullet-svl 3.1.6.4, dm-control 1.0.9 + mujoco 2.3.1.post1 (venv 안에서만, 시스템은 3.8.0), click 8.0.4, termcolor 2.0.1, absl-py six
  - DP kitchen 코드 py3.10 호환: collections.Mapping → collections.abc.Mapping (임시 폴더 사본)
  - block_pushing horizon 12 → 지연 d ≤ 3
  - 동기 재현 (50 ep): block mean 0.218 (공식 0.21), kitchen 0.577 (0.57), transport 0.84 (0.87)
  - 본 비교 (200 ep, 5 방법): RS vs BID 같은 가중치 28 비교 모두 |t| ≤ 1.4 → 차이 없음
    kitchen 은 4개 완료로 포화, block 정책 자체가 약함 (p2 ~0.1)

## 2026-11-29 저자 BID 이식 비교 (_tmp/bid_full)
- 우리 BID(bid.py)는 후방 일관성만 사용함을 확인. 저자 코드(bid_diffusion/sampler/multi.py bidirectional_sampler)는
  후방 상위 N/3 필터 + β^t 가중 L2 거리 + positive(후보 간 다수결) 항 + 선택적 weak 모델 negative 항.
- weak 없는 저자 BID를 author_bid.py 로 이식 (N=64, num_mode=3, β=0.5, η=0.5, 비정규화 공간 거리).
- run_eval.py / run_job.sh / jobs.txt(146 작업): 6과제, 기존 결과와 같은 env seed (PushT 500ep, 나머지 200ep).
- analyze.py: 저자BID vs 우리BID vs RS-RTC 짝지은 t.
- 결과 (146 작업 오류 없음): 저자BID vs 우리BID 28비교 중 |t|≥2 는 3개(transport d2 +, d4 −, kitchen d7 −, 방향 혼재 → 잡음 수준).
  Tool Hang d0~4 에서 저자BID 가 일관되게 +2.5~8%p (개별 t ≤ 1.7). RS−저자BID: Tool Hang d0 −11.5%p (t −2.5), kitchen d7 +1.7%p (t +2.1), 나머지 |t|<1.7.

## 2026-12-07 연구 재정립: 논문 및 기초 개념 정립 (_tmp/bid_analysis/)
- 파이프라인 확정: 논문·기초 개념 정립(이번 세션) → BID 문제점 분석 → 해결 방법 고려 → 실험 (뒤 단계는 다음 세션)
- 연구 축: NPU가 아니라 재샘플링을 기여의 중심에 둔다. 비용 함수를 BID 문제점 분석 후 다시 정한다
- BID 원 논문 확인: 동기식 closed-loop, 지연 미고려. L_B는 이전 선택 chunk의 미실행 나머지와의 ρ^τ 가중 L2, L_F는 강한/약한 정책 대조, argmin
- RTC 논문의 BID: Kinetix에서만 비교. 후방 항에 RTC soft mask 가중치 사용(공개 코드), 논문 설정 N=32+약한 32, K=3 (코드 기본값 N=16 후방만, 그림 5 설정 미확인)
- RTC 그림 5 수치를 벡터 PDF에서 추출: BID−RTC = d0 −.001, d1 −.016, d2 −.042, d3 −.075, d4 −.065
- 문서: README.md, 01_concepts.md, 02_paper_review.md, 03_bid_problems.md, assets/rtc_fig5/
- BID 원 논문 전체(본문 + 부록 A–E, arXiv 소스) 정독 → 02_paper_review.md §1. 핵심: DP 시뮬 h=1(기준이 1스텝 전 계획), N=16 K=3 ρ=0.5, ρ·K·가중치 ablation 없음, L_F 이득 작음(VQ-BeT closed 41.4→43.8), L1이 L2보다 나음, 지연 키워드 없음
- 논문 ρ=0.5 vs 저자 코드 기본 beta=0.99 불일치 기록

## 2026-12-07 BID 저자 코드 대조 (_tmp/bid_analysis/04_code_comparison.md)
- 저자 공식 코드를 reference/bid_diffusion/ 에 받음 (YuejiangLIU/bid_diffusion, 커밋 0e3c18f, tarball). 출처는 reference/README.md
- 저자 이식본(author_bid.py)은 weak 부분만 빼고 저자 bidirectional_sampler 와 같음을 한 줄씩 확인
- 저자 negative 항 index 불일치: dist_neg[i,j]=‖strong_j−weak_i‖ 를 j 로 topk → weak i 의 값을 strong i 점수에서 뺌 (contrastive_sampler 동일). L_F 효과 해석 근거 약함
- 우리 build_prefix_weights 는 index 0 (cycle 직전 실행 행동, o−1 이전)에 가중치 1. 저자·executed_prefix_cost 는 제외. d=0 에서 정규화 cost 의 34%
- 저자 설정: N=15, num_mode=3, β=0.5, DDPM 100 step, 지연 0, ratio=0.5(AH=8)/0.985(AH=1)

## 2026-12-07 워크스페이스 BID 를 저자 로직으로 수정
- src/rs_rtc/samplers/bid.py: 저자 bidirectional_sampler (weak 없음) 와 같은 로직으로 교체. 후방 β^t (index o−1 … H−s−1, 비정규화 L2) → 상위 N//num_mode 필터 → positive 항, ratio 결합, 첫 chunk positive 선택. executor prefix_weights 는 선택에 안 씀
- factory.py: bid 를 별도 생성 (action_normalizer, first_action_index, execute_steps, beta=0.5, num_mode=3)
- configs: bid_n64_eta05_frozen 항목 삭제 (eval_async_robomimic, sweep_by_delay_val, sweep_by_delay_robomimic_val), eval_async.yaml 주석에 beta/num_mode 추가
- 검증: 같은 후보에서 author_bid.py 와 선택 200/200 일치. PushT 40스텝 에피소드 실행 정상 (_tmp/smoke/bid_author_logic_smoke.py)
- 이 날짜 이전 results 의 bid_* 는 옛 로직 (RTC soft mask 가중 제곱오차 argmin)
- HF lerobot/diffusion_pusht_keypoints main 이 새 형식(input_features)·새 가중치로 바뀌어 로딩 실패 → pretrained.py 에 revision 58570fc (기존 실험 스냅샷) 고정

## 2026-12-07 새 로직 BID 재평가 (검증 seed, sweep_by_delay_val*)
- bid_n64_eta05 (N=64, η=0.5, β=0.5, num_mode=3) × 3과제 × d 0,1,2,4,7 × 200ep (shard 4개, 60작업, 오류 없음)
- 옛 로직 결과는 results/metrics/sweep_by_delay_val*/old_bid_logic/, _tmp/sweep_by_delay/out/*/s*/old_bid_logic/, logs/old_bid_logic/ 로 이동
- 작업 목록 jobs_bid_new.txt, 분석 compare_new_bid.py (출력 compare_new_bid.txt)
- 결과: 75 개별 비교 중 |t|≥2 는 7개, 방향 혼재 (우연 기대 ~4개). 새 BID ≈ naive (합산 |t|≤1.7)
  - 합산 성공률 |t|≥2: 새−옛 BID d2 +5.8%p (t 2.8), 새−RS 기존 가중치 d0 +4.3%p (2.2), d2 +5.0%p (2.5)
  - Tool Hang d4 에서 새 BID 가 낮음 (naive 대비 −9%p t −2.1, RS 확정 λ1000 대비 −10.5%p t −2.4)

## 2026-12-07 BID 문제점 분석 (P1·P2·P4) 시작 (_tmp/bid_analysis/diag/)
- 서버: GPU (H200), 컨테이너 airlab_hw_rtc_gpu, 사용자 지정 GPU 1·2·3. robomimic 은 이 컨테이너에 환경 없음 → Tool Hang 수집은 NPU 서버에서 run_collect.sh 로 실행 필요
- 방법: naive 폐루프 주행 (드라이버 = 후보 0 번) 중 chunk 마다 후보 64 (η 0.5), 같은 초기 노이즈의 RS-RTC 2종 (soft, 확정만, λ1000), 생성 중 d 스텝 실행 직후 최신 관측으로 만든 fresh 후보 64 를 저장
  - fresh 관측은 이전 chunk 실행으로 정해지므로 선택 규칙과 독립 → 반응성 지표 react = 실행 구간과 fresh 분포의 k-NN 거리
- 파일: collect_candidates.py, run_collect.sh, selection_rules.py, analyze.py, .gitignore (out/**/*.npz 제외), 결과 out/{task}/
- 진단 seed: PushT 300000~, robomimic 4700000~ (본 실험·검증 seed 와 분리)
- 스모크 (d2, 1 ep): resampling 0 회 chunk 18 개에서 RS-RTC 선택 = 후보 중 하나 (차이 2e-4), 1 개는 cost 동점 (1e-7 차) 으로 다른 후보
- PushT 수집 시작 14:21 (d 0,1,2,4,7 × 100 ep, shard 2, GPU 1·2·3)
- PushT 수집 완료 14:41 (10 프로세스 오류 없음, d 별 chunk 2368/2327/2515/2631/3109)
- analyze.py 대각 제외 버그 (0×inf = NaN) 수정 후 분석. 결과 _tmp/bid_analysis/05_problem_analysis.md, out/pusht/analysis/
  - 반응성 손실 대부분은 지연 자체 (후보 중 최선도 naive→하한 차이의 15~30% 만 줄임)
  - P1: d ≥ 1 기각 (soft·미실행 항·RS 가 react 개선, 낡은 사분위에서도 개선), d = 0 지지 (soft +.0022 t 13, rs_soft +.0033, 낡을수록 증가)
  - P4: 미실행 겹침 cost ↔ react 후보 내 Spearman .37~.56 (일치), 과거 index 0 은 .03~.09 (무관)
  - P2: PushT 다봉 chunk 1~3% → 판단 보류
  - 수정 방향: cost 에서 index 0 … o−1 제외, 가이던스 강도를 d 에 연동 (d = 0 약하게/끔), 미실행 항 유지, 다수결 항 불채택

## 2026-12-07 BID 문제점 분석 과제 확장 (5개 과제 추가)
- 사용자 지시: 과제를 추가해 BID 문제점 분석. 리샘플링 조건·수정 방향은 정하지 않음 (범위 밖으로 넘어간 관측 가능 지표 추가는 되돌림)
- GPU 컨테이너에 conda 환경 /opt/conda/envs/rs_mm (python 3.10) 구성: _tmp/bid_analysis/diag/setup_env.sh (NPU venv_robosuite12 와 같은 조합, Dockerfile 미반영)
  - 추가 해결: gym 0.21 은 pip<24.1 필요, robosuite 포크 'from collections import Iterable' 패치, gym-pusht·huggingface-hub·safetensors·matplotlib 추가
- 자산 다운로드: assets/robomimic (scripts/download_robomimic.sh), _tmp/multimodal/assets (download.sh + transport 데이터셋 압축 해제, kitchen Mapping 패치), _tmp/multimodal/.gitignore 추가
- 수집: Square, Tool Hang, Block Pushing (d 0~3), Kitchen, Transport × 100 ep, GPU 1·2·3, 15:07~16:30, 오류·불안정 0
- 분석 추가: 상황별 (낡음, 퍼짐, 맞는 후보 희소성, 진행 위치, 그리퍼 충돌), cross_task.py → out/cross_task.txt
- 결과 (05_problem_analysis.md 갱신, 이전 PushT 기반 '수정 방향' 절은 삭제)
  - 문제 1 (지연 미고려) 6개 과제 공통 확인: author_bid 의 exec_err 개선이 실행 구간만 맞춤보다 작음
  - 문제 2 (고르기만) 확인: rs_soft exec_err −75~−79% vs argmin −52~−56% (robomimic d4). 단 반응성 손해도 증폭
  - 문제 3: 다수결 항은 robomimic d ≤ 2 에서 react 개선 (−14~−38%), PushT 는 d ≥ 2 효과 없음
  - 문제 4 (오래된 기준): d = 0 6개 과제 모두 해로움. d ≥ 1 은 robomimic 계열에서 해로움 (Transport d1 +96%, d4 +12%), PushT·Block·Kitchen 은 이득. 손해는 낡은 chunk·그리퍼 충돌 chunk (2~6%) 에 집중
  - 문제 5: robomimic 에서 미실행 겹침 항이 손해의 큰 몫
  - 문제 6: robomimic 다봉 chunk 8~22%, 모드 변경 chunk 에서 soft 55~82%·unexecuted 79~90% 가 옛 모드 선택 (naive 18~28%)

## 2026-12-07 목적 함수 변형 오프라인 비교 (_tmp/bid_analysis/diag/offline_objective.py)
- 기존 수집 데이터 (6 과제) 재사용. 후보 64 개 위 선택 확률로 지표 기대값을 정확히 계산 (naive = 균등)
- 변형: soft_argmin (현재), soft_ess50, exec_argmin, exec_lam100/1000, exec_sigma, exec_ess50/20, author_bid
- 결과: out/objective_summary.txt, out/{task}/analysis/objective.csv
  - 미실행 구간 제거 (soft_argmin → exec_argmin): exec_err 거의 같음, robomimic react 손해 약 절반 (Tool Hang d1 +56 → +24 %, Transport d1 +94 → +39 %), d=0 손해 사라짐. jump 개선은 10~40 % 줄어듦
  - argmin → 가중 샘플링: robomimic 에서 exec_lam1000 은 exec_err 거의 유지 (Tool Hang d1 −59 %) 하면서 react 손해 +24 → +8 %. 단 PushT·Kitchen 에서는 λ1000 이 약함 (ESS 0.8~0.96) → 고정 λ 는 과제 간 이식 안 됨
  - ESS 맞춤: exec_ess50 은 모든 과제·지연에서 react 손해 거의 없음 (최대 +6 %), exec_err 개선은 argmin 의 약 절반
  - 그리퍼 충돌 chunk: 모든 변형에서 손해 남음 (exec_ess50 +8~+43 %). 오래된 후보에 정보가 없는 경우라 목적 함수로는 줄일 수만 있음

## 2026-12-07 목적 함수 변형 폐루프 검증 (_tmp/bid_analysis/closed_loop/, src 미수정)
- samplers.py: RsRtcVariantSampler (RsRtcSampler 상속) — 비용 구간 soft/executed, λ 고정/ESS 맞춤 (step 마다 이분 탐색, 선형 증가), 마지막 argmin/가중 샘플링
- methods.yaml: naive, rs_soft (d 0,1,2,4), rs_exec_argmin, rs_exec_lam1000, rs_exec_ess50, rs_exec_ess20 (d 1,2,4). N=64, η=0.5
- run_eval.py (AsyncChunkExecutor, 샘플러 난수 = env seed 로 방법 간 짝짓기), run_all.sh (작업 480 개, xargs 동시 60), analyze.py (paired t, naive·rs_soft 대비)
- 과제 PushT (seed 200000~), Tool Hang, Transport (seed 4500000~) × 200 ep, GPU 1·2·3, 컨테이너 airlab_hw_rtc_gpu 에서 18:06 시작
- 스모크 테스트 3 과제 통과. 에피소드당 PushT 17 s, Tool Hang 52 s, Transport 43 s (동시 60) → 예상 2~3 h
- 완료 20:12 (480 작업 모두 종료코드 0, 각 조합 200 ep). 결과: closed_loop/out/summary.txt, summary.csv (analyze.py 는 scipy 가 있는 rs_mm python 으로 실행)
  - Tool Hang: rs_soft 가 naive 대비 성공률 하락 (d0 −11.5, d1 −9, d4 −11.5 %p, t ≈ −2.1~−2.7). rs_exec_lam1000 (실행 구간 + 가중 샘플링) 은 naive 수준 회복 (+1.5/+7.5/+1.5), rs_soft 대비 +10.5~+13 %p (t 2.5~3.1), exec_err 는 rs_soft 와 같음, jump 개선 약간 작음
  - rs_exec_argmin 은 Tool Hang d1 −8.5, d4 −7.5 %p → argmin 자체도 robomimic 에서 해로움 (오프라인 결과와 일치)
  - ESS 맞춤 (ess50/20): exec_err 개선이 절반 이하로 약해지고 성공률 이득 없음 (Tool Hang ess20 d2·d4 −8 %p)
  - PushT·Transport: 성공률 차이 대부분 잡음 수준 (±3.3 %p 표준오차). exec_argmin d4 만 +8.5 (t 1.9), +7.5 (t 2.4)
  - 비교 약 45 회라 |t| ≈ 2 는 경계 수준

## 2026-12-08 RTC 목적 그대로 + 수단만 리샘플링 (closed_loop 추가)
- 사용자 지적: 목적함수를 바꾸기 전에 RTC 와 같은 목적에서 수단 (역전파 → 리샘플링) 만 바꾼 기준선부터 봐야 함
- 기존 rs_soft 는 W (soft mask) 는 RTC 와 같지만 강도 (λ1000 선형) 와 마지막 argmin 이 달라 수단만 바꾼 비교가 아니었음
- samplers.py: rtc_guidance_weight 옵션 — RTC 가이던스 가중치를 likelihood −(κ/2)ΣW‖Y−x̂‖² 로 보고 λ_k = κ_k ΣW / 2, κ_k = min(1/r², βτ/(1−τ)), β=5
  - 환산 λ (PushT 스케줄): 초반 1~5, 마지막 step 280~570 (λ1000 선형보다 훨씬 약함)
- methods.yaml: rs_rtc_faithful (soft, RTC 환산 강도, 가중 샘플링, N=64, η=0.5), rtc_paper (실제 RTC, β=5, η=0, CUDA Graph), d 0,1,2,4
- 스모크: rtc_paper 의 robomimic exec_err 가 naive 수준 (Tool Hang 0.066, Transport 0.156, 1 ep) — robomimic 에서 RTC 는 이번이 처음, 전체 결과로 확인
- 전체 실행 (작업 192 개, GPU 1·2·3, 동시 60) 08:52 시작, 로그 out/run_all_rtc.log
- 09:08 중단 후 재시작 (사용자 지시: CUDA Graph 켜기). run_eval.py 에 cuda_graph 옵션 전달, rs_rtc_faithful 에 cuda_graph: true
  - 중단 시 xargs 가 남아 새 작업을 띄우고 있었음 → xargs 종료 후 정리 (pkill -f 가 자기 bash -c 도 죽이는 점 주의)
  - 검증: PushT d1 s0 25 ep 를 eager 결과와 비교 → 모든 지표 차이 0. 생성 p50 733 ms (60 병렬 eager) → 47 ms
  - 단독 프로파일 (Tool Hang 1 ep 20.5 s): robosuite 물리 13.8 s (67 %, 제어 1 스텝당 물리 25 회 + OSC), chunk 생성 5.4 s (26 %)
  - 재시작 후 60 병렬 에피소드 시간: faithful PushT 15 s, Tool Hang 40 s, Transport 40 s / rtc_paper (batch 1 역전파) 28, 76, 74 s
  - 09:12 재시작, 로그 out/run_all_rtc.log
- 완료 10:10 (재시작 후 168 작업 모두 종료코드 0, 조합당 200 ep). out/summary.txt 갱신
  - rtc_paper: 성공률 naive 와 차이 없음 (|t| ≤ 1.7). 일관성 개선 약함 (exec_err Tool Hang −12~−17 %, Transport −16~−18 %, PushT −6~−12 %)
  - rs_rtc_faithful: 성공률 naive 와 차이 없음 (모든 과제·지연 |t| ≤ 1.1), exec_err Tool Hang −72~−79 %, Transport −64~−69 %, jump 개선은 rs_soft 에 근접
  - rs_soft 대비 faithful: Tool Hang +7~+12 %p → rs_soft 의 손해는 RTC 목적 (미실행 감쇠 구간 포함) 이 아니라 λ1000 선형 강도 + argmin 에서 옴
  - 이전 결론 '미실행 구간이 손해 원인' 은 강도·선택 방식과 섞여 있었음 (사용자 지적대로 기준선 먼저가 맞았음)

## 2026-12-08 src RS-RTC 에 'RTC 를 리샘플링으로 그대로 옮긴 방법' 반영 (사용자 결정)
- 결론 근거는 성공률만 사용 (일관성·jump·반응성 지표는 검증 안 된 지표라 해석에서 제외, 사용자 지적)
- src/rs_rtc/samplers/rs_rtc.py: rtc_guidance_weight (RTC 가중치 β → λ_k = κ_k ΣW/2), final_selection (argmin | sample) 추가. 기본값은 기존 동작 그대로
  - potential_scale(step_index, target) 로 시그니처 변경 (Kalman move 도 같은 step 세기 사용)
- src/rs_rtc/samplers/factory.py: 두 옵션 전달
- configs/eval_async.yaml, eval_async_robomimic.yaml: rs_rtc_n64_rtc_weight 추가 (β=5, sample, N=64, η=0.5), 옵션 주석 추가
- 검증: pytest 6 passed. _tmp/bid_analysis/closed_loop/check/compare_src_sampler.py — PushT 정책, 20 경우 × 2 설정 (새 방법 / 기본 λ1000 argmin) 에서 실험용 샘플러와 출력 bit 일치 (불일치 0)

## 2026-12-08 구조 정리: 제안 방법만 src/rs_rtc, 실험 환경은 experiments/, NPU 제거 (사용자 지시)
- src/rs_rtc: ddim.py (DDIM 스케줄 + 기본 chunk 샘플러), inpainting.py (목표·soft mask·cost), sampler.py (RS-RTC)
  - 노이즈 예측기 호출을 denoiser(x_t, timesteps[B], cond) 로 변경 (시간 사인 특징은 experiments/denoiser.py 에서 계산), time_embed_dim 인자 제거
- experiments/: policies/, envs/ (pusht, robomimic), baselines/ (rtc, bid, replacement), executor.py, denoiser.py, factory.py, evaluation.py, utils/
- NPU 제거: npu/compile.py, NpuDenoiserRuntime, scripts/bench_latency.py, configs/bench_latency.yaml 삭제. configs backend npu → cuda, eval_sync 는 cuda|cpu
- docker/gpu/ → docker/ (compose 마운트 경로 ../.. → ..), pyproject 에 experiments 패키지 포함 (컨테이너 pip install -e . 재설치)
- .gitignore 정리 (NPU 항목 제거, .pytest_cache 추가, 죽은 주석 제거), README 폴더 구조·실행 방법 갱신 (연구 내용 절의 NPU 서술은 그대로)
- 검증: pytest 6 passed. 리팩터링 전후 eval_async 비교 (_tmp/refactor_check/): PushT 11 방법 × 3 ep, Tool Hang 4 방법 × 1 ep → 모든 지표 차이 0. eval_sync cuda 2 ep, summarize_results 동작 확인
- 깨진 것: _tmp 의 옛 import 경로 사용 스크립트 (closed_loop, diag, multimodal 등) — _tmp 정리 때 처리

## 2026-12-08 _tmp 정리 (사용자 지시)
- 삭제 항목별 목적·결론·결과 위치를 _tmp/archive.md 에 기록한 뒤 삭제 (끝난 실험 11 개, 결과 백업 csv 3 개, 일회성 스크립트, bid_analysis 로그·확인용 출력, multimodal 의 NPU 서버 전용 실행 스크립트)
- 남김: history.md, archive.md, bid_analysis/ (문서, diag/, closed_loop/), multimodal/ (로더, run_eval.py, 자산)
- 남은 코드 import 를 새 구조 (rs_rtc.ddim/inpainting/sampler, experiments.*) 로 수정, 실행은 rs_rtc/ 에서 PYTHONPATH=src:. (rs_mm python 에는 패키지 미설치)
- 스모크 (GPU 1, 1 ep): closed_loop pusht·transport, diag 후보 수집 pusht, multimodal kitchen 모두 정상, 출력은 삭제

## 2026-12-08 설정·코드·결과 정리: 방법 4 개만 유지 (사용자 지시)
- 남긴 방법: naive_async (가이던스 없음), bid_n64 (BID, 논문 표·그림이 쓰는 η=0), rtc_paper (RTC 역전파), rs_rtc (제안 방법, 이전 이름 rs_rtc_n64_rtc_weight)
- 설정: sweep_lambda/beta/by_delay*, eval_sync*.yaml 삭제. eval_async.yaml, eval_async_robomimic.yaml (rtc_paper 추가), render.yaml 을 4 방법 기준으로 재작성
- 코드 삭제: scripts/eval_sync.py, baselines/replacement.py, RTC 예전 이식 (rtc_vjp, RtcPaperSampler 하나로 합침, eager 도 그래프와 같은 함수 사용),
  RS-RTC 의 λ 선형·argmin·Kalman move·확정 구간 치환 (RsRtcSampler(denoiser, schedule, H, Da, η, β, ess_threshold)), 실행기 execute_steps·frozen_only, 노이즈 예측기 임의 batch
- 결과 삭제: eval_async 의 bid_n64_eta05·rs_rtc_kf_n64·rs_rtc_n64_gpu·rtc_vjp, robomimic 결과 중 naive_async·bid_n64 외, metrics/render·smoke_executed_prefix, eval_sync*, summary_main·main_npu500·rs_rtc_gpu_npu, render naive npz, results/logs
  - 남긴 결과는 docs/make_figures.py·make_tables.py 가 읽는 파일 (rs_rtc_n64·per_step·bench_latency·λ/β 선택 실험·렌더 npz·mujoco 영상 포함)
- 검증: pytest 6 passed. 폐루프 검증 결과 (closed_loop/out, 샘플러 난수 = env seed) 와 에피소드 단위 비교 → PushT 5 ep, Tool Hang 2 ep × (naive, rtc_paper, rs_rtc) 모든 지표 동일. BID 1 ep 동작 확인
  - (다른 세션의 _tmp 정리로 _tmp/refactor_check 기준 결과가 지워져 폐루프 결과를 기준으로 사용)
- 깨진 것: _tmp/bid_analysis/closed_loop/samplers.py (RsRtcSampler 옛 인자로 상속)
- tests/ → _tmp/tests/ (사용자 지시). 실행: python3 -m pytest _tmp/tests (6 passed)
- rs_rtc.egg-info, .pytest_cache, __pycache__ 삭제. egg-info 를 지워도 편집 설치 import 유지 확인 (pip PEP 660 설치 정보는 site-packages 쪽)
- 2026-12-08 README 갱신: NPU 서술·옛 방법 설명(λ 선형, argmin)·미검증 지표·RESULT.md 링크 제거, 현재 RS-RTC(RTC 목표·세기 + resampling)·4개 방법·성공률 지표·robomimic 실행법·테스트 명령 반영. docker-compose 주석의 rs_rtc_n64 → rs_rtc
