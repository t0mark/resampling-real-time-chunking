# reference

## bid_diffusion

Bidirectional Decoding (BID, Liu et al., arXiv 2408.17355, ICLR 2025) 공식 코드

- 저장소: https://github.com/YuejiangLIU/bid_diffusion
- 브랜치: main
- 커밋 SHA: 0e3c18fa3255a78713fe9882c89c794e5f498052 (2025-10-19)
- 다운로드 날짜: 2026-12-07 (HTTPS tarball, git 미사용)

### BID 샘플링 구현 위치

- `bid_diffusion/diffusion_policy/sampler/multi.py` : `bidirectional_sampler` (backward coherence + forward contrast), `contrastive_sampler`
- `bid_diffusion/diffusion_policy/sampler/single.py` : `coherence_sampler` (backward 단독), `ema_sampler`, `cma_sampler`
- `bid_diffusion/diffusion_policy/sampler/metric.py` : 거리 함수 (`euclidean_distance`, `coverage_distance`)
- `bid_diffusion/diffusion_policy/sampler/base.py`, `condition.py` : 배치 전/후처리, 노이즈 생성기
- 연결 지점: `bid_diffusion/diffusion_policy/env_runner/{pusht_keypoints,robomimic_lowdim,kitchen_lowdim}_runner.py` (`set_sampler`, `set_reference`, 샘플러 호출)
- 평가 진입점: `bid_diffusion/eval_bid.py` (weak 모델 로드, `--nsample/--nmode/--decay/--reference`)
- 하이퍼파라미터 스크립트: `bid_diffusion/script/eval_bid.sh`
