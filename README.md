# RS-RTC: 역전파 없이 particle resampling으로 하는 Real-Time Chunking

## 연구 내용

- **RTC (arXiv 2506.07339):** 비동기 action chunking 방법.
  - 이전 chunk 중 실행이 확정된 앞부분(prefix)을 inpainting 목표로 두고 새 chunk를 생성한다.
  - 목표: RTC soft mask 가중 오차 Σ_j W_j ‖Y_j − x̂0_j‖².
  - UNet을 거치는 역전파(VJP)로 가이던스를 계산한다. 가이던스 세기는 min(β, (1−τ)/τ · 1/r²), β = 5.
- **RS-RTC (제안 방법):** RTC의 목표와 가이던스 세기는 그대로 두고, 역전파 대신 particle resampling(SMC)으로 푼다.
  - particle N = 64개를 고정 batch로 함께 역확산한다 (순전파만 사용).
  - 매 DDIM step마다 x̂0를 추정하고 RTC soft mask 가중 오차 c를 계산한다.
  - 가중치를 exp(−λ_k·c)로 갱신한다. λ_k = κ_k·ΣW/2, κ_k = min(1/r², β·τ/(1−τ)) (RTC 가이던스 세기를 환산한 값).
  - ESS < 0.5N이면 systematic resampling을 한다 (마지막 step 제외).
  - DDIM η = 0.5 노이즈로 복제된 particle을 다시 갈라지게 한다.
  - 마지막에 최종 가중치에 비례해 particle 1개를 추출한다.
- **실험 설정**
  - 지연 d(제어 스텝)는 시뮬레이션으로 재현한다. d ∈ {0, 1, 2, 4, 7}.
  - PushT: 공개 사전학습 정책 `lerobot/diffusion_pusht_keypoints` (DDIM 10 step, horizon 16, 실행 8), 500 에피소드.
  - Square, Tool Hang: robomimic 사전학습 Diffusion Policy, 200 에피소드.
  - 모든 방법이 같은 seed를 쓴다.
- **비교 방법** (설정 이름)
  - `naive_async`: 가이던스 없는 비동기 실행
  - `bid_n64`: BID (후보 64개 중 선택, 저자 공식 코드 로직)
  - `rtc_paper`: RTC (역전파 가이던스, 원 논문 공식 코드 식)
  - `rs_rtc`: RS-RTC (제안 방법)
- **지표:** 성공률 (PushT는 최대 reward(coverage) 함께 기록).

## 폴더 구조

```
rs_rtc/
├── README.md, CLAUDE.md, pyproject.toml
├── src/rs_rtc/              # 제안 방법 (torch 만 사용)
│   ├── ddim.py              #   DDIM 스케줄·갱신, 기본 chunk 샘플러 (가이던스 없음)
│   ├── inpainting.py        #   inpainting 목표, RTC soft mask 일치 가중치, 가중 cost
│   └── sampler.py           #   RS-RTC: RTC 목적·세기 그대로, particle resampling 과 최종 가중 샘플링
├── experiments/             # 실험 환경
│   ├── policies/            #   diffusion_unet.py: 조건부 1D UNet / pretrained*.py: PushT·robomimic 사전학습 가중치 로딩
│   ├── envs/                #   pusht.py: gym-pusht 래퍼 / robomimic.py: robosuite 래퍼
│   ├── baselines/           #   rtc.py: RTC (역전파) / bid.py: BID
│   ├── executor.py          #   지연 d 비동기 chunk 실행기
│   ├── denoiser.py          #   UNet 실행 래퍼 (cuda | cpu, CUDA Graph)
│   ├── factory.py           #   방법 설정 → 샘플러
│   ├── evaluation.py        #   방법 1개 × 지연 1개 조합의 에피소드 반복과 CSV 저장
│   └── utils/               #   logging.py: 콘솔·results/logs 동시 기록 / cuda_graph.py: CUDA Graph 캡처·재생
├── scripts/
│   ├── eval_async.py        # 비동기 평가 (방법 × 지연)
│   ├── summarize_results.py # eval_async CSV를 방법 × 지연별로 집계
│   ├── download_robomimic.sh
│   └── render/              # 렌더 기록(npz) → MuJoCo 3D 영상 도구 (src, experiments 와 독립)
├── configs/                 # eval_async.yaml: PushT 본 실험 / eval_async_robomimic.yaml: Square·Tool Hang / render.yaml: 렌더링
├── docker/                  # GPU 평가용 Dockerfile, docker-compose.yml
├── docs/                    # 논문 초안, 그림·표 생성 스크립트 (이전 버전 결과 기준)
├── reference/               # 참고 코드 (BID 저자 코드)
├── assets/                  # (다운로드, git 제외) Franka 모델, robomimic 체크포인트·데이터셋
├── _tmp/                    # 작업 기록·분석 (AI agent 용), tests/: 단위 테스트
└── results/
    ├── metrics/             # eval_async*/(평가 CSV), sweep_lambda_val/·sweep_beta_val/(λ·β 값 비교 실험), summary_main500.csv(집계). 이전 버전 결과로 docs/ 그림·표가 사용
    ├── render/              # 렌더 기록 npz (eval_async.py --render), mujoco/ 3D 영상
    └── logs/                # 실행 로그
```

## 실행 방법

- **환경:** `docker/docker-compose.yml` 상단의 사용법 주석을 따른다 (컨테이너 `airlab_hw_rtc_gpu`).
  - 패키지 설치: `pip install -e .` (`rs_rtc`, `experiments` 두 패키지)
- **평가 (PushT):** `python3 scripts/eval_async.py` (방법: naive_async, bid_n64, rtc_paper, rs_rtc)
  - 일부만 실행: `--methods rtc_paper rs_rtc --delays 0 4 --episodes 10`
- **평가 (Square, Tool Hang):** 컨테이너의 robomimic 환경(`rs_mm`)에서 실행한다.
  - `LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin PYTHONPATH=src:. /opt/conda/envs/rs_mm/bin/python scripts/eval_async.py --config configs/eval_async_robomimic.yaml --task tool_hang_ph`
  - 체크포인트는 먼저 `scripts/download_robomimic.sh`로 받는다.
- **GPU 지정:** `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<번호>`
- **실행 장치 대체:** `--backend cuda|cpu`, `--device-index N` (결과 파일 이름은 방법 이름 그대로)
- **집계:** `python3 scripts/summarize_results.py --name main` → `results/metrics/summary_main.csv`
- **단위 테스트:** `python3 -m pytest _tmp/tests`
- **렌더링:** `python3 scripts/eval_async.py --config configs/render.yaml --methods rs_rtc --render` → `python3 scripts/render/render_mujoco.py`
  - MuJoCo CPU 렌더링에 `mujoco`, `libosmesa6`, `imageio[ffmpeg]`이 필요하다.
  - Franka 모델은 `assets/franka_emika_panda/`에 둔다. mujoco_menagerie 저장소의 `franka_emika_panda` 폴더다.

## git 제외 의존성

`.gitignore`로 제외되어 새 환경에서 따로 준비해야 하는 파일이다.

- `assets/franka_emika_panda/`: mujoco_menagerie 저장소의 Franka 모델 (렌더링용)
- `assets/robomimic/`: Square·Tool Hang 체크포인트(`.ckpt`)와 데이터셋(`.hdf5`). `scripts/download_robomimic.sh`로 받는다
- PushT 정책: 실행 시 HF `lerobot/diffusion_pusht_keypoints`에서 자동으로 받는다 (revision `58570fc` 고정)
- `*.csv`, `*.log`: 평가 결과와 로그. 필요한 수치는 `_tmp/` 문서에 정리되어 있다
- `_tmp/` 안의 `*.ckpt`, `*.hdf5`, `official_logs/`: 다중 모드 과제·BID 실험용 체크포인트, 데이터셋, 공식 학습 로그
