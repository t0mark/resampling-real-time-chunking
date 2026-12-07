# 04. BID 코드 대조: 저자 공식 코드 vs 우리 코드

`03_bid_problems.md` §3의 1번 항목이다.

## 0. 대상

| 이름 | 파일 | 비고 |
|---|---|---|
| 저자 BID | `reference/bid_diffusion/diffusion_policy/sampler/multi.py` `bidirectional_sampler` | 커밋 0e3c18f (`reference/README.md`) |
| 저자 후방 단독 | `reference/bid_diffusion/diffusion_policy/sampler/single.py` `coherence_sampler` | 논문의 "L_B만" ablation에 해당 |
| 저자 이식본 | `_tmp/bid_full/author_bid.py` `AuthorBidSampler` | 약한 모델 없음 |
| 우리 BID | `src/rs_rtc/samplers/bid.py` `BidSampler` | cost는 `samplers/base.py`, 가중치는 `envs/async_executor.py` |

- 저자 설정은 `script/eval_bid.sh`를 따른다: N = 15, num_mode = 3, β(decay) = 0.5, PH = 16, o = 2, AH = 8(open-loop) 또는 1(closed-loop). 약한 모델은 epoch 50 체크포인트다(성공률 0.25, 강한 모델은 0.909).
- 저자 정책은 DDPM 100 step이다(`train_diffusion_unet_lowdim_workspace.yaml`). 확률적이라서 같은 관측에서도 후보들이 갈라진다.
- `n_latency_steps`는 0이다. 저자 실험에는 지연이 없다.

## 1. 대조표

| 항목 | 저자 BID | 저자 이식본 | 우리 BID |
|---|---|---|---|
| 기준 chunk | 이전에 **선택한** chunk를 AH만큼 민 것 (`action_pred[:, AH:]`) | 같음 (`target.prefix_actions`) | 같음 (`build_target`, s만큼 이동) |
| 후방 구간 | index o−1 … PH−AH−1 | 같음 | index 0 … H−s−1. **index 0…o−2도 포함** (§2.2) |
| 후방 가중치 | β^i, 정규화 (β = 0.5) | 같음 | RTC soft mask: 확정 구간 1, 이후 지수 감쇠 |
| 거리 | 시점별 L2 노름(제곱 아님)의 가중합 | 같음 | 시점별 **제곱** L2의 가중 평균 |
| 행동 공간 | 비정규화 (`predict_action` 출력) | 비정규화 | 정규화 [−1, 1] |
| 후방 필터 | 후방 거리 상위 N // num_mode개만 남김 (15 → 5) | 같음 (64 → 21) | 없음 |
| positive 항 | 남은 후보끼리 chunk 전체 평균 L2, 가까운 K//2개 평균 (자기 제외) | 같음 | 없음 |
| negative 항 | 약한 모델 N개 생성 → 후방 필터 → 강한 후보와의 거리 (§2.1 버그 있음) | 없음 | 없음 |
| 결합 | ratio · 후방 + (1−ratio) · (pos − neg), ratio = (PH·β)² / ((PH·β)² + AH²) | 같음 (neg 없음) | 후방만 |
| ratio 값 | AH = 8: 0.5, AH = 1: 0.985 | s = 8: 0.5 | — |
| 첫 chunk | 후방 없음. 필터 없이 N개 전체에서 positive 최소 | 같음 | `chunks[0]` (무작위) |
| 확정 구간 | 개념 없음 | 개념 없음 | 가중치 1 |
| 샘플러 | DDPM 100 step | DDIM, η = 0.5 | DDIM, η = 0 또는 0.5 |

**저자 이식본은 약한 모델 부분만 빼고 저자 코드와 같다.** 구간, 가중치, 거리, 필터, positive 항, ratio, 첫 chunk 처리를 한 줄씩 대조해 확인했다. 지난 세션(2026-11-29)의 "저자 BID vs 우리 BID" 비교는 유효하다.

## 2. 발견 사항

### 2.1 저자 코드의 negative 항은 index가 어긋나 있다

`multi.py` L188–195:

```python
src_expand = action_strong_batch['action_pred'].unsqueeze(1)   # [B, 1, K, ...]
tar_expand = action_weak_batch['action_pred'].unsqueeze(2)     # [B, K, 1, ...]
dist_neg = euclidean_distance(src_expand, tar_expand)          # [b, i, j] = ‖strong_j − weak_i‖
values, _ = torch.topk(dist_neg, k=topk, largest=False, dim=-1)  # j(강한 후보)에 대해 topk
dist_avg_neg = values.mean(dim=-1)                              # → 약한 샘플 i의 값
...
dist_avg = dist_avg_prior * ratio + (dist_avg_pos - dist_avg_neg) * (1 - ratio)   # 강한 후보 i의 점수에서 뺌
```

- `dist_avg_neg[i]`는 "약한 샘플 i에서 가장 가까운 강한 후보들까지의 평균 거리"다. 그런데 이 값을 **강한 후보 i의 점수에서 뺀다.** 강한 후보 i와 약한 샘플 i는 둘 다 각자의 집합에서 후방 거리 순위가 i번째일 뿐, 서로 관계가 없다.
- 그래서 이 항은 강한 후보 i가 약한 샘플들과 얼마나 먼지를 재지 못한다. 후방 순위에 묶인 값이 더해지는 셈이다.
- index 순서는 작은 텐서로 직접 확인했다: `d[i, j] = ‖s_j − w_i‖`.
- `contrastive_sampler`(L7)에도 같은 패턴이 있다.
- positive 항은 거리 행렬이 대칭이라 영향이 없다.
- RTC 공개 코드(Kinetix)의 BID는 후보별로 Σ‖a − a⁺‖ − Σ‖a − a⁻‖를 따로 구현했다(`02_paper_review.md` §2.2). 그쪽에는 이 문제가 없다.
- **P3와의 관계:** 논문에서 L_F의 이득은 작고 표준편차와 겹쳤다(VQ-BeT closed 41.4 → 43.8). Diffusion Policy 결과는 이 코드로 나왔으므로, L_F의 효과는 의도한 대조가 아닐 수 있다. 저자에게 확인하거나 수정본으로 재현하기 전까지는 L_F의 효과를 판단할 근거가 약하다.

### 2.2 우리 가중치는 과거 행동(index 0 … o−2)에 가중치 1을 준다

- `build_prefix_weights`는 `frozen_count = (n_obs_steps − 1) + d`로 index 0부터 1을 채운다. PushT(n_obs = 2)에서 index 0은 cycle 시작 직전에 이미 실행된 행동이다. 새 chunk가 실행할 일도 없고, 생성 중에 실행되는 행동도 아니다.
- 저자 코드는 이 구간을 뺀다(`start_overlap = n_obs_steps − 1`). 우리 지표 `executed_prefix_cost`도 index o−1부터 잰다.
- 이 차이는 **d = 0에서 가장 크다.** 우리 가중치(H = 16, s = 8)를 정규화하면 index 0이 전체 cost의 34%를 차지한다. `01_concepts.md` §3의 "d = 0이면 확정 구간이 없다"와 코드가 다르다.

| d | index 0 가중치 | index 1 … 7 가중치 (원값) |
|---|---|---|
| 0 | 1 | .712 .488 .316 .189 .099 .041 .010 |
| 2 | 1 | 1 1 .631 .368 .189 .077 .018 |
| 4 | 1 | 1 1 1 1 .488 .189 .041 |
| 저자 (β = 0.5, 정규화) | 없음 | .504 .252 .126 .063 .031 .016 .008 |

- 이 index가 성능에 영향을 주는지는 검증하지 않았다. 물리적으로는 "직전 행동과 이어진다"는 의미가 있어 무조건 잘못이라고 보기는 어렵다. 다만 `03_bid_problems.md` §2의 "d = 0에서 RS-RTC가 BID보다 나쁘다"와 연결해 볼 후보다.
- RTC 원 코드(Kinetix)는 관측 스텝 오프셋이 없어서 이 문제가 생기지 않는다. 우리가 Diffusion Policy의 `n_obs_steps − 1` 오프셋을 옮기면서 생긴 차이로 보인다.

### 2.3 감쇠 모양: 저자는 훨씬 앞쪽에 몰려 있다

- 저자 β = 0.5 가중치는 첫 시점이 50%, 처음 3 스텝이 88%다.
- 우리 가중치(d = 0, index 1 이후 정규화)는 첫 시점이 38%, 처음 3 스텝이 82%다. d가 커지면 확정 구간이 평평하게 1이 된다.
- 저자 실험의 주 설정(closed-loop, AH = 1)에서는 기준이 1스텝 전 계획이다. 앞쪽 몇 스텝만 강하게 맞추는 것이 "직전 행동과의 연속성"에 해당한다.

### 2.4 거리 척도: 제곱 여부와 정규화 공간

- 저자: 시점별 노름(제곱 안 함). 큰 편차 한두 개에 덜 민감하다.
- 우리: 제곱이라 큰 편차를 강하게 벌한다. RTC 목적식과 같은 형태이며, RS-RTC의 potential exp(−λc)와 맞추기 위해 쓰는 것이다.
- 논문 거리 척도 ablation(Tab.5)에서는 L1이 L2보다 나았다(Lift 0.68 vs 0.58). 무엇이 "L2"였는지는 이 코드 기준으로 제곱하지 않은 노름이다.
- 정규화 공간 차이는 PushT(픽셀 2D, 두 축의 범위가 비슷함)에서는 작다. robomimic(위치와 회전 축의 범위가 다름)에서는 축별 가중치가 달라진다.

### 2.5 후방 필터와 positive 항의 의미

- 후방 필터(상위 1/3)를 거친 뒤 positive 항으로 고른다. 그래서 최종 선택은 **"이전 계획에 충분히 가까운 후보 중에서 다수파"**다. ratio = 0.5이면 후방 거리와 다수결 거리가 같은 비중이다.
- positive 항은 chunk 전체(PH)를 보고, 이전 계획과 무관하다. 저자 BID에서 반응성(최신 관측 반영)을 실제로 담당하는 것은 이 항이다. negative 항은 §2.1 때문에 의도대로 작동하지 않는다.
- 우리 BID에는 이 항이 없다. 그래서 순수한 "이전 계획에 가장 가까운 후보"를 고르고, P1(오래된 기준)에 더 노출된다.
- 기존 결과(Tool Hang d0~4에서 저자 이식본이 +2.5~8%p, 개별 t ≤ 1.7)는 이 항의 효과일 수 있다. 유의하지는 않았다.

## 3. 다음 단계에 주는 함의

1. **L_F를 그대로 가져오지 않는다.** 저자 구현의 negative 항은 index가 어긋나 있다. 반응성 항이 필요하면 positive(다수결) 항이나 수정한 대조 항을 따로 검토한다(`03_bid_problems.md` P3).
2. **index 0 … o−2 처리부터 정한다.** 비용 함수를 다시 정할 때 "확정 구간"을 index o−1 … o+d−2로 할지, 직전 행동을 포함할지 명시한다. d = 0 결과를 해석하는 데도 필요하다.
3. 저자 BID와 비교하는 실험은 이식본 그대로 써도 된다. 약한 모델은 우리 체크포인트에 대응하는 것이 없다. 버그 때문에 의미도 불분명하다.

## 4. 워크스페이스 BID 수정과 재평가 (2026-12-07)

### 4.1 수정 내용

- `src/rs_rtc/samplers/bid.py`를 저자 `bidirectional_sampler`의 로직으로 교체했다. 약한 모델이 없으므로 negative 항은 빠지고, §2.1의 index 오류도 해당되지 않는다. §1 대조표의 "저자 이식본" 열과 같다.
- 같은 후보 chunk를 넣었을 때 `_tmp/bid_full/author_bid.py`와 선택이 200/200 일치했다.
- `factory.py`: `beta`(기본 0.5)와 `num_mode`(기본 3)를 config에서 받는다.
- 저자 로직은 executor의 RTC 가중치를 쓰지 않는다. 그래서 `frozen_only` BID 항목(`bid_n64_eta05_frozen`)을 config 3개에서 지웠다.
- 옛 로직(RTC soft mask 가중 제곱오차의 argmin) 결과는 각 결과 폴더의 `old_bid_logic/`으로 옮겼다.
- 작업 중 HF `lerobot/diffusion_pusht_keypoints`의 main이 새 형식과 새 가중치로 바뀐 것을 발견했다. `policies/pretrained.py`에 기존 실험 스냅샷 `58570fc`를 revision으로 고정했다.

### 4.2 재평가 설정

- 검증 seed 세트(`configs/sweep_by_delay_val.yaml`, `sweep_by_delay_robomimic_val.yaml`)
- `bid_n64_eta05`: N = 64, η = 0.5, β = 0.5, num_mode = 3
- 3개 과제(PushT, Square, Tool Hang) × d = 0, 1, 2, 4, 7 × 200 에피소드
- 비교 대상은 같은 seed의 기존 결과다: 옛 BID, Naive, RS-RTC 3종(확정 구간만 λ100, 확정 구간만 λ1000, 기존 가중치 λ1000)
- 지표: PushT는 덮은 비율, robomimic은 성공률. 같은 seed 짝 비교의 t를 쓰고 |t| ≥ 2를 유의로 본다
- 분석: `_tmp/sweep_by_delay/compare_new_bid.py`, 출력 `compare_new_bid.txt`

### 4.3 결과

**과제별 평균** (PushT 덮은 비율 / Square·Tool Hang 성공률)

| d | 과제 | 새 BID | 옛 BID | Naive | RS 확정 λ100 | RS 확정 λ1000 | RS 기존 가중치 |
|---|---|---|---|---|---|---|---|
| 0 | PushT | .962 | .966 | .962 | .959 | .963 | .948 |
| 0 | Square | .925 | .945 | .935 | .940 | .930 | .930 |
| 0 | Tool Hang | .540 | .495 | .580 | .570 | .550 | .440 |
| 1 | PushT | .947 | .959 | .958 | .963 | .958 | .949 |
| 1 | Square | .960 | .940 | .915 | .945 | .925 | .925 |
| 1 | Tool Hang | .505 | .515 | .515 | .540 | .515 | .475 |
| 2 | PushT | .957 | .956 | .966 | .957 | .942 | .950 |
| 2 | Square | .935 | .900 | .915 | .935 | .935 | .900 |
| 2 | Tool Hang | .510 | .420 | .520 | .455 | .485 | .435 |
| 4 | PushT | .965 | .958 | .964 | .967 | .954 | .955 |
| 4 | Square | .905 | .925 | .895 | .895 | .905 | .905 |
| 4 | Tool Hang | .405 | .485 | .495 | .470 | .510 | .460 |
| 7 | PushT | .934 | .923 | .925 | .940 | .924 | .924 |
| 7 | Square | .875 | .890 | .870 | .890 | .910 | .910 |
| 7 | Tool Hang | .425 | .425 | .375 | .415 | .445 | .445 |

**3개 과제 합산 성공률 차이: 새 BID − 비교 대상** (%p, 괄호는 t)

| d | 옛 BID | Naive | RS 확정 λ100 | RS 확정 λ1000 | RS 기존 가중치 |
|---|---|---|---|---|---|
| 0 | +0.2 (0.1) | +0.2 (0.1) | −1.2 (−0.6) | 0.0 (0.0) | **+4.3 (2.2)** |
| 1 | −1.2 (−0.6) | 0.0 (0.0) | −3.5 (−1.7) | +0.7 (0.3) | +0.7 (0.3) |
| 2 | **+5.8 (2.8)** | +1.7 (0.8) | +1.7 (0.8) | +2.5 (1.2) | **+5.0 (2.5)** |
| 4 | −2.7 (−1.2) | −3.5 (−1.6) | −1.7 (−0.8) | −2.3 (−1.0) | −2.5 (−1.2) |
| 7 | +0.5 (0.2) | +3.8 (1.7) | −1.3 (−0.6) | −2.8 (−1.3) | −2.8 (−1.3) |

**과제별 비교에서 |t| ≥ 2인 경우** (75개 중 7개)

| 비교 | 과제, d | 차이 | t |
|---|---|---|---|
| 새 − 옛 BID | Tool Hang, 2 | +.090 | +2.1 |
| 새 − Naive | Square, 1 | +.045 | +2.2 |
| 새 − Naive | Tool Hang, 4 | −.090 | −2.1 |
| 새 − RS 확정 λ100 | PushT, 1 | −.016 | −2.1 |
| 새 − RS 확정 λ1000 | Tool Hang, 4 | −.105 | −2.4 |
| 새 − RS 기존 가중치 | Tool Hang, 0 | +.100 | +2.5 |
| 새 − RS 기존 가중치 | Square, 1 | +.035 | +2.0 |

### 4.4 해석

- **새 BID는 Naive와 일관된 차이가 없다.** 모든 d에서 합산 |t| ≤ 1.7이다. 과제별 유의 결과 7개는 방향이 섞여 있고, 우연히 나올 것으로 기대되는 개수(75 × 0.05 ≈ 4)와 크게 다르지 않다.
- **옛 BID와도 대체로 같다.** d = 2에서만 합산 +5.8%p(t 2.8)로 나았다. 다른 d에서는 차이가 없어서, 비교 대상이 여러 개인 상황에서 이 하나만으로 결론을 내리기 어렵다.
- **d = 0:** 새 BID가 RS 기존 가중치보다 나았다(+4.3%p, t 2.2). 다만 옛 BID와는 차이가 없다(+0.2%p). RS 기존 가중치가 d = 0에서 약하다는 기존 관찰(`03_bid_problems.md` §2)과 같은 방향이다. §2.2의 index 0 가중치 문제와 연결해 볼 후보다.
- **Tool Hang d = 4:** 새 BID가 Naive보다 9%p, RS 확정 λ1000보다 10.5%p 낮았다. 이 조건에서 옛 BID는 .485였다.
- **방법 간 차이가 전반적으로 작다.** 이 검증 세트에서는 Naive 대비 보정이 필요하다는 신호 자체가 약하다. RTC 논문의 Kinetix(Naive와 RTC의 차이 0.13~0.16)와 대조적이다. 비용 함수를 비교하려면 차이가 드러나는 벤치마크가 필요하다(`03_bid_problems.md` §4).
