# 02. 논문 정리

- §1 BID 원 논문: Liu et al., "Bidirectional Decoding: Improving Action Chunking via Guided Test-Time Sampling", arXiv 2408.17355 (ICLR 2025)
- §2 RTC 논문에서의 BID: Black, Galliker, Levine, "Real-Time Execution of Action Chunking Flow Policies", arXiv 2506.07339 (2025)

## 1. BID 원 논문

- 출처: arXiv e-print 소스(tarball, 2025-04-28 빌드)의 `.tex` 전체(본문 + 부록 A–E)와 그림 PDF를 직접 읽음.
- 번호 표기: 섹션/식 번호는 소스 구조로 확인. **그림/표 번호는 소스 내 float 등장 순서로 매긴 추정치**(컴파일본과 다를 수 있음 → [번호 추정]).
  - 본문: Fig.1 teaser, Fig.2 expert 결정과정, Fig.3 (c,h)-learner, Fig.4 BID 도식 + Alg.1, Fig.5 1D 시뮬, Fig.6 DP 7과제 비교, Fig.7 스케일링/병용, Tab.1 VQ-BeT 노이즈, Tab.2 VQ-BeT 시간, Fig.8 dynamic placing, Fig.9 dynamic picking.
  - 부록: Fig.10 분포 해석, Tab.3 1D TV거리, Fig.11 h vs c, Fig.12 forward contrast ablation, Fig.13 EMA decay, Tab.4 VQ-BeT 확장 ablation, Tab.5 거리 척도, Tab.6 하이퍼파라미터.
  - 부록 섹션: A(추가 실험: A.1 1D, A.2 h vs c, A.3 contrast ablation, A.4 EMA, A.5 VQ-BeT ablation, A.6 거리척도), B(논의: 해석/관련기법), C(구현: C.1 시뮬, C.2 실로봇), D(논의: option discovery, long context), E(증명: E.1 가정, E.2 정의, E.3 C-R 부등식, E.4 open vs closed).
- 그림에서 읽은 수치는 막대 픽셀 판독값이며 "≈"로 표시(±0.01 수준 오차 가능, **미검증**).

### 1.1 문제 설정 및 이론 분석

#### 1.1.1 문제
- Action chunking(여러 스텝 행동을 예측·재계획 없이 실행)의 효과가 연구마다 상반됨: ACT/DP는 필수라 보고, VQ-BeT는 실환경에서 해롭다고 보고 [Abstract, §1, §3.1].
- 저자 주장: chunk 길이를 늘리면 **과거 행동에 암묵적으로 조건화**되어 시연의 temporal dependency를 더 잘 포착하지만, **최근 상태 관측을 잃어** 예기치 않은 상태에 대한 reactivity가 떨어짐 → consistency–reactivity trade-off [Abstract, §1, §3.2 summary].

#### 1.1.2 정식 설정 [§3.1]
| 기호 | 의미 |
|---|---|
| z_t | latent variable: 계획 전략(subgoal), 개인 선호(handedness) 등. 여러 스텝 지속, 시연마다 다름 → "latent strategy" [§3.1, Fig.2] |
| π(a_{t:t+l} \| s_{t-c:t}) | chunk 정책. c=context length, l=prediction length |
| h ∈ [1, l] | action horizon(재계획 없이 실행하는 스텝 수). (c,h)-policy |
| (k,1)-expert | π*(a_t \| s_{t-k:t}, z_{t-k:t}). k = 시연의 temporal dependency 길이 [§3.2] |
| (c,h)-learner | 실행 chunk의 마지막 스텝 t에서 π_(c,h)(a_t \| s_{t-h-c:t-h}, a_{t-h:t-1}) — c개 과거 상태 + chunk 내 h-1개 과거 행동만 봄 [§3.2] |

- "temporal dependency" 정식화: expert의 a_t가 k스텝 과거 상태와 z에 의존(k>c+h, Assumption 1) [§3.2, App.E.1].
- 분석 지점: 실행 chunk의 **마지막 스텝**(expert와 차이가 최대) [§3.2].

#### 1.1.3 가정 [App.E.1]
- **Assumption 1**: c + h < k (정책이 모델링하는 범위가 시연의 의존 길이보다 짧음). 위반 시 α_b=0이 되어 긴 horizon의 이점이 사라진다고 언급.
- **Assumption 2**: 최적 π_(c,h)는 관측 안 된 상태를 implicit dynamics P̂_train(s_{t'}|s_{t'-1},a_{t'-1})로 추론하며, 이 모델은 π_(c,h)와 π_(c,h+d)에서 동일. 즉 π_(c,h) = E_{미관측 s ~ P̂_train}[π_(k,1)(a_t|s_{t-k:t}) | 관측].

#### 1.1.4 정의 [§3.2 비공식, App.E.2 공식]
비교 대상: 같은 c, horizon h vs h+d (d>0). π_h는 최근 상태 τ_f={t-h-d+1 : t-h}를 보고, π_{h+d}는 더 오래된 상태 τ_b={t-h-d-c : t-h-c-1}와 그 사이 행동을 봄 [§3.2, Fig.3].
| 정의 | 내용 |
|---|---|
| Expected Observation Advantage α | 상태를 관측하는 정책이 얻는 기대 divergence 감소. α_b = min E[L(π_(c,h),π*)\|C] − min E[L(π_(c+d,h),π*)\|C] ≥ 0, α_f도 유사(π_(c,h+d) 대비) [App.E.2 식 (alpha),(alpha_f)] |
| Maximum Inference Disadvantage ε | 미관측 상태를 잘못 추론했을 때 가능한 최대 loss. ε_f(π_{h+d}가 최근 상태 모름), ε_b(π_h가 과거 상태 모름) [App.E.2] |
| Forward inference P_f(t) | P(S_t=g_t \| S_{t-1}=g_{t-1}, A_{t-1}=a_{t-1}), 결정론 환경=1, stochastic일수록 작음. δ_f = P̂ − P (implicit dynamics 오차) [§3.2] |
| Backward inference P_b(t) | P(S_t=g_t \| S_{t+1}=g_{t+1}), 행동 미조건이라 일반적으로 엔트로피 큼. δ_b 유사 [§3.2] |
| Diversity of past strategies | expert 하의 P(a_{t'-1},…,a_{t'-d} \| s_{t'})의 분산 [§3.2] |
| "stochasticity" | P_f가 작음(전이 노이즈) / "모델 오차"는 \|δ_f\| 큼 [§3.2, Remark 3] |
| "reactivity" | 공식 정의 없음. 최근 상태 관측에 의한 이점 α_f로 간접 표현 [§3.2] (추론: 별도 수식 정의는 없음) |

보조 결과: Prop.(context valuable) — 같은 h에서 context를 늘리면 최적 loss가 비증가 [App.E.2]; Prop. α_f ≤ ε_f, α_b ≤ ε_b [App.E.2].

#### 1.1.5 주요 명제 [§3.2, App.E.3–E.4]
- **Proposition 1 (Consistency-Reactivity Inequalities, Eq.2)**: L은 비선형·비음수·convex, C = {a_{t-h:t-1}} ∪ S⁺(공통 관측 상태). Δ_d = min E[L(π_{h+d},π*)|C] − min E[L(π_h,π*)|C]에 대해
  `α_f − ε_b(1 − Π_{τ∈τ_b} P_b(τ)(P_b(τ)+δ_b(τ))) ≤ Δ_d ≤ ε_f(1 − Π_{τ∈τ_f} P_f(τ)(P_f(τ)+δ_f(τ))) − α_b`
  - Remark 1: 각 정책의 이점은 추가 정보(α), 불이익은 잘못된 추론 확률로 스케일된 ε.
- **Corollary 2 (Consistency, Eq.3)**: train=test, 결정론 환경, a_t가 τ_b 상태에 영향받음, δ_f≈0, past strategy diversity ≠ 0, ε_f 유한 ⇒ π_{h+d}가 더 좋음(Δ_d ≤ −α_b < 0). Remark 2: 시연의 전략 다양성이 클수록 긴 horizon이 유리.
- **Corollary 3 (Reactivity, Eq.4)**: P_f 작음(stochastic) 또는 P_f·|δ_f| 모두 큼(모델 오차), temporal dependency가 시간에 따라 감소해 ε_b 작음, a_t가 τ_f 상태에 영향받음 ⇒ π_h가 더 좋음. Remark 3: 결정론 환경이어도 implicit dynamics가 부정확(분포 이동/학습 난이도)하면 발생.
- **Corollary (App.E.4)**: h=0(closed-loop) vs d(open-loop) 비교, 고-stochastic에선 closed-loop, 결정론+전략 다양성에선 open-loop가 전체 궤적 divergence에서 유리.
- **chunk 길이 결론**: "there is no universally optimal choice of action horizon across all conditions" — 두 요인 모두 클 때 horizon 튜닝은 본질적 trade-off [§3.2 summary].

#### 1.1.6 이론 검증 실험 (1D) [§5.1, Fig.5, App.A.1 Tab.3]
- 상태 {s_0..s_10}, s_5에서 "최근 5개 상태가 모두 s_5가 아니면" 정지(idle), 전진 성공확률 1−δ. h ∈ {1,2,3,5,7,10}.
- TV 거리(낮을수록 좋음) [Tab.3]:

| δ \ h | 1 | 3 | 5 | 7 | 10 |
|---|---|---|---|---|---|
| 0.0 | 4.03 | 2.07 | 1.54 | 1.06 | **0.00** |
| 0.2 | 1.43 | 0.94 | **0.39** | 0.71 | 1.32 |
| 0.4 | **0.36** | 0.42 | 0.59 | 0.835 | 1.11 |
- 참고: 소스에 미사용 초안(toy.tex)이 있으며 거기선 k=3으로 기술 — 최종본은 "five"(§5.1). 


### 1.2 방법 [§4, Alg.1, Fig.4]

#### 1.2.1 프레임워크 (Test-time search) [§4.1, Eq.5]
- 매 스텝 N개 chunk 샘플 → `a* = argmin_{a∈A} L_B(a) + L_F(a)` (Eq.5). 가중치 계수 없음, 단순 합.
- 동기: closed-loop 재샘플링은 chunk 간 일관성을 깨 전략 간 oscillation 유발; "샘플 수를 늘리면 consistent pair를 찾을 확률이 증가" [§4.1].
- 정책 자체는 변경하지 않음(샘플 선택만으로 분포에 개입) [App.B].

#### 1.2.2 Backward coherence L_B [§4.2, Eq.6]
- `L_B = Σ_{τ=0}^{l-1} ρ^τ ‖a^{(t)}_{t+τ} − a^{(t-1)}_{t+τ}‖_2`
- 참조 â = 직전 스텝(t−1)에 **선택된** chunk {a^{(t-1)}_{t-1}, …, a^{(t-1)}_{t+l-1}} (아직 실행 안 된 겹치는 구간과 비교).
- ρ: "decay hyperparameter to account for growing uncertainty over time" [§4.2]. 기본 ρ=0.5 [Tab.6].
- 목적: (i) 일관된 latent strategy 유지, (ii) 예기치 않은 변화에 부드럽게 반응 [§4.2].
- 표기 불일치: 본문은 "l−1 overlapping steps"라 하나 합은 τ=0..l−1(l항) [§4.2] (사소).
- 기본 L2, L1/cosine도 가능 [§4.2, App.A.6].

#### 1.2.3 Forward contrast L_F [§4.2, Eq.7]
- `L_F = (1/N)( Σ_{a⁺∈A⁺} Σ_{τ=0}^{l} ‖a^{(t)}_{t+τ} − a⁺_{t+τ}‖_2 − Σ_{a⁻∈A⁻} Σ_{τ=0}^{l} ‖a^{(t)}_{t+τ} − a⁻_{t+τ}‖_2 )`
  - A⁺ = A \ {a}: strong policy π의 다른 샘플(양성), A⁻: weak policy π'의 샘플(음성). 시간 decay 없음(τ=0..l).
- 동기: 같은 전략 내 suboptimal 샘플은 (i) 학습 모델 하 낮은 likelihood, (ii) 모델–expert 괴리에서 발생 → LLM의 self-consistency, contrastive decoding에서 착안 [§4.2].
- **Trimming(K)**: A⁺/A⁻가 모두 같은 전략이 아니므로 "previous decision에서 크게 벗어난 샘플 제거" — Alg.1: 각 집합에서 **L_B 최소 K개**를 골라 A⁺, A⁻ 구성 [Alg.1 line 3, §4.2]. 본문 문장은 "Eq.7에서 K개의 가장 작은 거리값을 합산"으로 표현 — Alg.1과 표현이 다소 다름(어느 거리 기준인지 모호, Alg.1을 따르면 L_B 기준). 정규화 계수는 K가 아닌 1/N로 표기 [Eq.7].
- **Weak policy**: early underfitting checkpoint, "expected to be further from the expert" [§4.2].
  - DP: strong 100–1000 epoch, weak 10–100 epoch [App.C.1].
  - VQ-BeT: strong=LeRobot 최고 공개 체크포인트, weak=본문 "100 epochs" [§5.2.3] vs 부록 "100k iterations" [App.C.1] — **논문 내 불일치**.
  - 실로봇 dynamic picking(UMI 체크포인트): early checkpoint 없어 **음성 샘플 생략**(positive만) [App.C.2].

#### 1.2.4 Alg.1 절차 [Alg.1]
1. π, π'에서 각 N개 샘플 → A, A'
2. 각 샘플 L_B 계산
3. L_B 최소 K개로 A⁺ (⊂A), A⁻ (⊂A') 구성
4. L_F 계산
5. 총손실 최소 a* ∈ A 선택
6. â ← a* (decision memory 갱신)
- "모든 단계 병렬 가능 → 현대 GPU에서 overhead 적당" [§4.2].

#### 1.2.5 변형/조합
- BID + EMA, BID + Warmstart 병용 [§5.2.2, Fig.7 right].
- Open-loop BID(VQ-BeT) [Tab.1, Tab.4].
- 해석: backward 단계가 과거 결정으로 behavioral mode 식별, forward 단계가 target 분포 하 저-likelihood 샘플 제거 [App.B, Fig.10].


### 1.3 실험

#### 1.3.1 설정
| 항목 | 값 | 출처 |
|---|---|---|
| 시뮬 과제 | Push-T(206 demo, 2D 속도), Robomimic Lift/Can/Square/Transport/Tool Hang(각 MH 300 ep), Franka Kitchen(566 demo, p4) | §5, App.C.1 |
| 기반 정책 | Diffusion Policy(state 입력), VQ-BeT(Push-T, LeRobot, temperature 0.5) | §5.2, App.C.1 |
| prediction length l | 16 | Tab.6, App.C.1 |
| action horizon | DP 시뮬: **1 (closed-loop)** | App.C.1 |
| N, K, ρ | 16, 3, 0.5 | §5.2.1, Tab.6 |
| EMA λ | 0.5 | §5.2.1, Tab.6 |
| 평가 | 100 episode × 3 seed | §5.2.1 |
| 지표 | 성공률(Push-T는 test score로 추정, 미검증), 평균 상대 향상 | Fig.6, Fig.7 |
| 베이스라인 | Vanilla(closed-loop, 첫 행동 실행), Warmstart(이전 결정으로 diffusion 초기 노이즈), EMA(temporal ensembling) | §5.2.1 |
| VQ-BeT 노이즈 | 실행 행동에 시간상관 Gaussian 노이즈(행동 크기로 스케일), 0.0/1.0/1.5 | §5.2.3 |
| 실로봇 | Franka(dynamic placing, 10 Hz, l=16, 2 카메라 256²) / UR5(dynamic picking, UMI 공개 DP) 각 20 ep | §5.3, App.C.2 |

#### 1.3.2 DP 7과제 closed-loop 비교 [Fig.6, 그림 판독 ≈]
| 과제 | Vanilla | Warmstart | EMA | BID |
|---|---|---|---|---|
| Push-T | ≈0.90 | ≈0.87 | ≈0.87 | **≈0.93** |
| Lift | ≈0.08 | ≈0.06 | ≈0.28 | **≈0.60** |
| Can | ≈0.89 | ≈0.91 | **≈0.95** | ≈0.94 |
| Square | ≈0.68 | ≈0.69 | ≈0.62 | **≈0.76** |
| Transport | ≈0.35 | ≈0.39 | ≈0.42 | **≈0.43** |
| Tool Hang | ≈0.47 | ≈0.48 | ≈0.50 | **≈0.53** |
| Kitchen | ≈0.22 | ≈0.20 | **≈0.65** | ≈0.64 |
- 텍스트 요약: BID는 vanilla 대비 **32% 상대 향상**, Push-T/Lift/Square/Tool Hang에서 EMA를 크게 상회, 나머지 경쟁적. Warmstart는 3/7, EMA는 2/7 과제에서 성능 저하 [§5.2.1].
- 주의: Lift vanilla가 Fig.6에선 ≈0.08, Tab.5에선 0.12±0.02 (별도 실행으로 추정, 미검증).
- 상대 향상은 과제별 상대향상의 평균으로 추정 — Lift(≈0.08→0.60)처럼 base가 낮은 과제가 평균을 크게 끌어올릴 수 있음 (추론).

#### 1.3.3 스케일링/병용 [§5.2.2, Fig.7]
- N ∈ {1,4,8,12,16} 상대향상 ≈ 0, 0.21, 0.26, 0.29, 0.32 — N=16에서 포화 안 됨 [Fig.7 left].
- 병용: Warmstart ≈0, EMA ≈0.15, BID 0.32(텍스트), Warmstart+BID ≈0.38(판독), **EMA+BID 0.46**(텍스트) [Fig.7 right, §5.2.2]. (그림 y축 눈금이 0.0/0.1/0.2/0.4/0.5로 0.3이 빠져 있어 막대 판독 신뢰 낮음.)

#### 1.3.4 VQ-BeT Push-T, 노이즈별 성공률(%) [Tab.1, Tab.4]
| 방법 | 0.0 | 1.0 | 1.5 | 평균 |
|---|---|---|---|---|
| Vanilla Open | 64.0 | 26.9 | 13.0 | 34.6 |
| BID Open | **66.1** | 31.4 | 16.0 | 37.8 |
| Vanilla Closed | 48.9 | 38.3 | 29.5 | 38.9 |
| EMA Closed | 52.6 | 35.7 | 18.4 | 35.6 |
| BID Closed | 54.4 | **45.3** | **31.7** | **43.8** |
- 무노이즈에선 open-loop가 closed-loop보다 우수(64.0 vs 48.9), 노이즈 커지면 역전 → 이론(Cor.2/3)과 정합 [Tab.1].
- EMA는 노이즈 증가 시 크게 저하(closed 1.5: 18.4) [App.A.5].

#### 1.3.5 실로봇 [§5.3, Fig.8, Fig.9, App.C.2]
| 과제 | 조건 | Vanilla | 기타 | BID |
|---|---|---|---|---|
| Dynamic placing (Franka) | static | ≈25% | — | ≈60% |
| | dynamic | ≈10% | — | ≈55% |
| Dynamic picking (UR5, dynamic) | | open ≈10%, closed ≈20% | EMA ≈45% | ≈90% |
- Dynamic placing: demo 150개(깨끗한 50 + 노이즈·다양한 100), 학습 중 컵은 에피소드 내 고정 [App.C.2].
- Dynamic picking static 조건 결과는 그림 없음, 텍스트로만 "유지" 주장 [App.C.2] (미검증).
- Dynamic placing의 vanilla 실행 방식(open/closed) 명시 불충분: "action chunk lasting for 1.6 seconds" 내 움직임을 반영 못 한다는 서술은 open-loop chunk 실행을 시사 [App.C.2] (미검증).

#### 1.3.6 기타 [App.A.2, Fig.11]
- Push-T DP, c와 h를 바꿔 Δh=h−c: −12≈0.65, −8≈0.73, −4≈0.85, 0≈0.82, 4≈0.85, 8≈0.88, 12≈0.91. context 확장은 초반 이득 후 급락(과적합/spurious feature 추정), horizon 확장은 견고한 향상.


### 1.4 Ablations

| 대상 | 존재 여부 | 결과 | 출처 |
|---|---|---|---|
| L_B only vs +positive vs +negative vs full (VQ-BeT) | O | 아래 표 | Tab.4 |
| Forward contrast 구성(DP 7과제, **open-loop**) | O | Vanilla(=forward contrast 없음) ≈0.770, Positive ≈0.793, Negative ≈0.795, Contrast ≈0.798 | App.A.3, Fig.12 |
| **L_F only (backward 없음)** | **X** | 보고 없음 | — |
| ρ | **X** | 0.5 고정, ablation 없음 | Tab.6 |
| N | O | Fig.7 left(DP), Tab.2(VQ-BeT: 1→49.1, 8→52.9, 16→54.2, 32→54.4 %) | §5.2.2–3 |
| K | **X** | 3 고정 | Tab.6 |
| 거리 척도 | O(3과제) | 아래 표 | App.A.6, Tab.5 |
| Weak policy 선택(epoch 등) | **X** | 단일 선택만, 민감도 없음 | App.C.1 |
| L_B+L_F 가중치 | **X** | 단순 합만 | Eq.5 |
| EMA decay 민감도(baseline) | O | 최적 decay: Push-T·Lift 0.75, Tool Hang 0.25 → 과제마다 다름 | App.A.4, Fig.13 |

VQ-BeT component ablation (성공률 %) [Tab.4]
| 방법 | Open 0.0 / 1.0 / 1.5 / 평균 | Closed 0.0 / 1.0 / 1.5 / 평균 |
|---|---|---|
| Vanilla | 64.0 / 26.9 / 13.0 / 34.6 | 48.9 / 38.3 / 29.5 / 38.9 |
| EMA | 64.1 / 27.6 / 12.9 / 34.9 | 52.6 / 35.7 / 18.4 / 35.6 |
| Backward only | 64.0 / 27.6 / 13.4 / 35.1 | 52.7 / 42.0 / 29.4 / 41.4 |
| + Positive | 65.6 / 29.7 / 15.7 / 37.0 | 53.8 / 44.1 / 30.4 / 42.8 |
| + Negative | 65.1 / 26.6 / 14.8 / 35.5 | 53.0 / 44.3 / 30.8 / 42.7 |
| BID (full) | 66.1 / 31.4 / 16.0 / 37.8 | 54.4 / 45.3 / 31.7 / 43.8 |
- 표준편차가 1–4%p 수준으로 Positive/Negative/Full 간 차이와 겹치는 경우 다수 [Tab.4] (추론: 통계적 유의성 미제시).
- Fig.12 ablation은 open-loop에서 수행되었고 "Vanilla"가 backward를 포함하는지 명시 불분명 [App.A.3] (미검증).

거리 척도 [Tab.5] (성공률)
| 과제 | Vanilla | L2 | L1 | Cosine |
|---|---|---|---|---|
| Square | 0.68±0.06 | 0.76±0.03 | 0.76±0.04 | 0.73±0.04 |
| Lift | 0.12±0.02 | 0.58±0.06 | 0.68±0.05 | 0.70±0.02 |
| Kitchen | 0.22±0.04 | 0.64±0.05 | 0.70±0.04 | 0.61±0.03 |
- 저자: 척도와 무관하게 큰 향상, L1이 기본 L2보다 우수 "untapped potential" [App.A.6].


### 1.5 저자가 밝힌 한계 및 실패 사례

- 계산 비용 [§6 Limitations]: "One major limitation of BID lies in its computational complexity. While the decoding computation can be fully parallelized on modern GPUs, it may remain expensive for high-frequency operations on low-cost robots."
- 짧은 context 한정 [§6]: "our analysis and method have been limited to policies with short context lengths, driven by their empirical effectiveness with limited human demonstrations."
- Backward 단독의 결함 [§4.2]: "the prior chunk could be suboptimal due to the lack of information at the previous time step (e.g., unexpected object motions). In such cases, selecting the next action chunk based solely on the prior may perpetuate suboptimality."
- 샘플 다양성 필요 [App.C.1]: "Since BID requires sample diversity, we set the temperature to be 0.5 for all methods" (VQ-BeT).
- Weak checkpoint 부재 시 음성 생략 [App.C.2]: "Due to the absence of an early checkpoint, we omitted negative samples in forward contrast."
- Contrast 구성요소 단독 사용의 실패 양상 [App.A.3]: "Without negative samples, our decoding method reduces to an approximate maximum a posteriori estimation, which can result in suboptimal decisions due to modeling errors. Conversely, without positive samples, the sampling process may be biased towards rare instances."
- BID 자체의 실패 사례(실패 영상/에피소드 분석)는 제시되지 않음. 실패 분석은 baseline(vanilla의 oscillation, EMA의 grasp 실패)에 대해서만 서술 [App.C.2].
- 과제별로 BID가 EMA보다 낮음: Can, Kitchen [Fig.6] (저자는 "competitive"로 표현 [§5.2.1]).

### 1.6 계산 비용

- VQ-BeT, A5000 [Tab.2]: N=1(vanilla) 13.2 ms / N=8 25.2 ms / N=16 25.9 ms / N=32 26.8 ms → "doubled computational overhead", 고급 GPU에선 덜 제약될 것이라 기대 [§5.2.3].
- 실행당 샘플 수는 strong N + weak N = 2N개(Alg.1 line 1) [Alg.1]. Weak 모델 추가 메모리/추론 필요 (추론: 논문에 메모리 수치 없음).
- **Diffusion Policy의 추론 시간은 보고되지 않음** (DP는 denoising 반복으로 VQ-BeT보다 비용이 큰데 시간 미제시) — 미보고.
- "computationally efficient" 주장 [§1] vs 한계 절의 "major limitation" [§6].


### 1.7 우리 연구 관점 메모 (P1–P5)

#### P1. Backward 참조가 오래된 관측 기반의 stale plan
- 사실: â는 t−1 시점에 선택된 chunk(t−1 관측 기반) [§4.2 Eq.6]. DP 시뮬은 h=1 closed-loop이라 참조는 **1스텝만** 오래됨 [App.C.1]. 또한 â 자체가 t−2 선택에 대한 L_B로 골라진 것이므로 결정이 연쇄적으로 이어짐 [Alg.1 line 6].
- 저자 인정: 직전 chunk는 "lack of information at the previous time step"으로 suboptimal할 수 있고 L_B만으로는 "perpetuate suboptimality" → L_F 도입 이유 [§4.2]. ρ는 "growing uncertainty over time"을 반영 [§4.2].
- 공백: staleness가 여러 스텝(지연·h>1)일 때 동작, ρ 민감도, 참조를 실행된 행동으로 정렬하는 방식 등은 **분석·실험 없음**.
- 추론: 지연이 d스텝이면 참조 chunk의 관측은 d+1스텝 전이 되어, 저자가 인정한 "suboptimality 지속" 위험이 커질 것으로 보이나 논문은 다루지 않음.

#### P2. 행동 공간 L2 거리 vs mode/strategy 동일성
- 저자 주장: L_B가 "encourages similar latent strategies" [§4.2], backward 단계가 "identifies the behavioral mode" [App.B, Fig.10]. 그러나 L2 근접이 동일 latent z를 의미한다는 **정식 근거나 측정(전략 라벨/클러스터 일치율 등)은 없음**.
- 이론(§3)은 z를 정의하지만, 방법(§4)에서 z와 거리척도의 연결은 직관(Fig.1 좌/우손잡이 예, Fig.10 1D 그림)뿐.
- 거리척도 ablation [Tab.5]: L1/cosine도 효과적, L1이 L2보다 좋음 → L2가 최적 척도가 아님을 저자 데이터가 보여줌. 다만 3과제·mode 식별 정확도 비교는 없음.
- EMA 실패를 "서로 다른 전략 평균"으로 설명하지만 "conjecture"로 명시 [§5.2.1, App.A.4].

#### P3. Forward contrast = 잡음 큰 샘플 기반 density-ratio 추정 + weak 모델 필요
- 논문 표현: "favor samples of high likelihood"/"removes samples with low likelihood under the target distribution using prior knowledge of positive and negative samples" [Abstract, App.B]; LLM contrastive decoding에서 착안 [§4.2]. **density ratio로서의 정식 유도·편향/분산 분석은 없음** (추론: 거리 평균 차를 likelihood 대리값으로 쓰는 휴리스틱).
- 샘플 규모: K=3개 양성/음성 대비 [Tab.6] — 추정 잡음에 대한 분석 없음.
- Weak 모델 의존: early checkpoint(10–100 epoch) 필요 [App.C.1]; 선택 민감도 ablation 없음; VQ-BeT weak 체크포인트 표기 불일치(100 epochs vs 100k iterations) [§5.2.3 vs App.C.1]; 없을 때는 음성 생략 [App.C.2].
- 기여 크기: VQ-BeT closed 평균 Backward 41.4 → Full 43.8(+2.4%p), open 35.1 → 37.8 [Tab.4]; DP open-loop Fig.12 ≈0.770 → ≈0.798(≈+3%p). 표준편차와 겹치는 구간 존재 [Tab.4]. 즉 closed-loop VQ-BeT에서 이득의 상당 부분(38.9→41.4)이 backward에서 나옴 (저자 데이터 기반 추론).
- L_F 단독(backward 없이) 결과는 없음.

#### P4. 두 항의 휴리스틱 결합
- Eq.5는 가중치 없는 단순 합 L_B + L_F [§4.1]. 가중치·정규화·스케일 매칭 ablation **없음**.
- 스케일 차이: L_B는 ρ^τ(ρ=0.5) 감쇠된 l항 합, L_F는 감쇠 없는 l+1항 거리의 (K개 합)/N 차이 [Eq.6, Eq.7] → 두 항의 상대 크기가 l, ρ, K, N에 따라 달라짐 (추론).
- 결합은 합 외에도 **K-trimming이 L_B 기준**이라 L_F의 참조집합 자체가 backward에 의존 [Alg.1 line 3] — 두 항이 독립적 기준이 아님.
- ρ, K ablation 없음 [Tab.6].
- 이론(§3)과 방법(§4)의 연결은 동기 수준: 결합 규칙을 Prop.1에서 유도하지 않음 (추론).

#### P5. Inference delay 미모델링
- 논문 전체에서 inference latency/지연/비동기 실행에 대한 모델링·실험 **없음** (소스 전체 키워드 검색: delay/latency/asynchronous 무결과, Fig.1 캡션의 "delayed reactions"는 open-loop chunk 실행으로 인한 반응 지연 의미) [Fig.1].
- 설정은 동기식: 매 스텝 관측→샘플링→선택→첫 행동 실행 [App.C.1 h=1, Alg.1]. 시뮬은 시간 정지 상태로 추론(추론: 시뮬 특성상).
- 관련 수치는 시간 측정뿐: VQ-BeT 13.2→25.9 ms(N=16) [Tab.2]; 실로봇 10 Hz(100 ms 주기) [App.C.2] — 지연이 제어 주기 안에 드는지 여부는 논의 없음. DP 실로봇 추론 시간 미보고.
- 한계 절은 "high-frequency operations on low-cost robots"에서 비용 문제만 언급 [§6].
- 추론: 지연 d가 있으면 BID의 â와 실제 실행 상태 간 정렬(어느 인덱스부터 비교할지), 실행 중 변경 불가 구간의 처리 등이 필요하나 논문은 침묵.


### 1.8 확인되지 않은 항목
- 그림/표 번호는 소스 순서 기반 추정.
- Fig.6, Fig.7, Fig.8, Fig.9, Fig.11, Fig.12, Fig.13 수치는 막대·점 픽셀 판독값.
- Fig.7 right y축 눈금 이상(0.3 누락) → 판독 신뢰 낮음; 32%/46%는 텍스트 값.
- Lift vanilla 수치 불일치(Fig.6 ≈0.08 vs Tab.5 0.12).
- VQ-BeT weak 체크포인트 표기 불일치(100 epochs vs 100k iterations).
- Push-T 지표가 성공률인지 coverage 기반 test score인지 본문 미명시(Fig.11은 "Test Score").
- Fig.12 "Vanilla"의 backward 포함 여부 불명확.
- 논문과 저자 코드의 감쇠값 불일치: 논문 ρ = 0.5 [Tab.6], 저자 코드 `sampler/multi.py` 기본 beta = 0.99(이전 조사). 저자 BID 이식본(`_tmp/bid_full/author_bid.py`)은 β = 0.5를 썼다.

## 2. RTC 논문에서의 BID

출처는 arXiv HTML 본문, arXiv 소스의 벡터 그림 PDF, 공개 코드 `github.com/Physical-Intelligence/real-time-chunking-kinetix`이다.

### 2.1 실험 범위

- BID는 **Kinetix 시뮬레이션에서만** 비교군으로 쓰였다(4.1절). 조건은 동적 과제 12개, H = 8, d = 0~4다.
  - 함께 쓴 비교군: Naive async, Temporal Ensembling(TE). hard masking은 RTC의 ablation이다.
- 실제 로봇 실험(4.2절)에서는 BID를 뺐다. 저자들이 밝힌 이유는 다음과 같다.
  > "We do not compare to BID [39] in the real world, as we found in simulation that it underperforms RTC while using significantly more compute—when applied to π0.5 with a batch size of 16, BID has 2.3 times the latency of our method (see A.3)."

### 2.2 지연 상황에 맞춘 BID 변형

논문 본문의 설명은 이것뿐이다(4.1절).
> "This strategy uses rejection sampling to keep continuity across chunks. We use a batch size of N=32, mode size of K=3, and a checkpoint trained for 8 epochs as the weak policy."

공개 코드로 확인한 내용은 다음과 같다.

| 항목 | 내용 | 코드 |
|---|---|---|
| 후방 항 | `get_prefix_weights(inference_delay, H − execute_horizon, H, "exp")`로 Σ_i W_i ‖a_i − prev_a_i‖₂ 계산. **RTC soft mask와 같은 가중치**: 확정 구간 1, 미실행 겹침 구간 지수 감쇠, 마지막 s 스텝 0 | `src/model.py:187-191` |
| 이전 chunk 정렬 | s만큼 밀어서 시간을 맞춤 | `eval_flow.py:121-136` |
| 전방 항 | 약한 정책으로 N개를 생성. 강한 집합과 약한 집합에서 각각 후방 손실 상위 K개를 a⁺, a⁻로 사용. Σ‖a − a⁺‖ − Σ‖a − a⁻‖를 N으로 나눠 후방 항에 더함 | `src/model.py:196-214` |
| 선택 | 강한 샘플 N개 중 argmin | `src/model.py:216-217` |
| 확정 구간 처리 | BID는 선택만 하고 덮어쓰지 않음. 다만 평가 루프가 모든 방법에서 이전 chunk의 앞 d 스텝을 실행함 | `eval_flow.py:119-127` |

- **미확인:** 공개 코드의 기본값은 `BIDMethodConfig(n_samples=16, bid_k=None)`이다. 이 설정에서는 후방 항만 쓴다(`model.py:182` 주석: "rejection sampling"). 논문에 적힌 설정(N=32, K=3, 약한 모델)과 다르고, 그림 5가 어느 설정에서 나왔는지는 확인하지 못했다.
- 후방 항에 RTC 가중치를 쓴다는 사실은 논문 본문에 없고, 코드에만 있다.

### 2.3 결과: 그림 5 (Kinetix 12개 과제 평균 성공률)

벡터 PDF에서 선의 좌표를 직접 추출한 값이다(오차 약 ±0.001). 점마다 2048번 시행했고, 음영은 95% Wilson 구간이다.

**지연 d별 (s = max(d, 1))**

| d | RTC | RTC hard | BID | Naive | TE | BID − RTC |
|---|---|---|---|---|---|---|
| 0 | .922 | .916 | .921 | .915 | .562 | −.001 |
| 1 | .893 | .849 | .877 | .753 | ≈.43 (축 밖) | −.016 |
| 2 | .842 | .817 | .801 | .708 | 축 밖 | −.042 |
| 3 | .747 | .732 | .672 | .584 | 축 밖 | −.075 |
| 4 | .618 | .619 | .552 | .493 | 축 밖 | −.065 |

**실행 구간 s별 (d = 1)**

| s | RTC | RTC hard | BID | Naive | BID − RTC |
|---|---|---|---|---|---|
| 1 | .893 | .848 | .877 | .753 | −.016 |
| 2 | .878 | .866 | .860 | .812 | −.018 |
| 3 | .863 | .856 | .846 | .787 | −.017 |
| 4 | .845 | .850 | .832 | .785 | −.013 |
| 5 | .834 | .830 | .816 | .753 | −.017 |
| 6 | .821 | .821 | .809 | .754 | −.012 |
| 7 | .796 | .796 | .776 | .716 (축 아래) | −.020 |

**Naive async 대비 개선폭 중 BID가 따라잡은 비율** (위 표로 계산)

| d | RTC − Naive | BID − Naive | 비율 |
|---|---|---|---|
| 1 | .140 | .124 | 89% |
| 2 | .134 | .093 | 69% |
| 3 | .163 | .088 | 54% |
| 4 | .125 | .059 | 47% |

읽을 수 있는 것:
- d ≤ 1에서는 BID ≈ RTC다. 차이가 신뢰구간 반폭(약 ±0.015) 수준이다.
- d ≥ 2에서는 BID가 RTC보다 0.04~0.075 낮고, 보정 효과의 절반가량만 낸다.
- Kinetix에서는 Naive async와 RTC의 차이가 뚜렷하다. 즉 "보정이 필요하다"와 "RTC가 효과 있다"가 성립하는 벤치마크다. PushT에서는 두 가지 모두 약했다.
- hard masking은 d = 1, s = 1에서만 크게 떨어진다. soft masking의 이점은 지연이 작고 실행 구간이 짧을 때 나타난다.
- 미추출: 과제별 12개 패널(y축 눈금 없음), TE의 d ≥ 2 값.
- 추출한 그림(`plots_sim.png`, `plots_sim_s.png`)과 추출 스크립트(`ext.py`, `grid.py`)는 `assets/rtc_fig5/`에 있다.

### 2.4 저자들의 평가와 계산 비용

- 관련 연구(5절):
  > "While Liu et al. [39] do not consider inference delay, the BID algorithm can be used to accomplish the same effect as our guidance-based inpainting. We compare to BID in our simulated benchmark, finding that it underperforms RTC while using significantly more compute."
  - 해석: BID 원 논문은 지연을 다루지 않았지만, BID의 "샘플링 후 선택" 방식을 RTC의 목표에 가져다 쓸 수 있다는 뜻이다. 성능이 같다는 뜻은 아니다.
- 결과(4.1절):
  > "RTC shows the most robustness to inference delays, outperforming BID, and the gap widens with increasing delay; note that BID uses significantly more compute than RTC by sampling batches of 64 action chunks, 32 from a strong model and 32 from a weak model."
- 지연 측정(부록 A.3, 표 1, π0.5, RTX 4090):

| 방법 | 지연 |
|---|---|
| vanilla π0.5 | 76 ms |
| RTC | 97 ms |
| BID (N=16, 전방 모델 없음) | 115 ms |
| BID (backbone 공유) | 169 ms |
| BID (전체) | 223 ms |

  > "BID slows down inference due to sampling batches of actions, whereas RTC slows down inference due to backpropagating through each denoising step."

- 우리 환경과의 대비: PushT UNet은 작은 모델이라 결과가 반대였다. RS-RTC(GPU, N=64)는 약 56~69 ms, RTC(GPU)는 약 287 ms였다. NPU에서는 batch에 따라 지연이 달라졌다. batch 1은 29 ms, 16은 36 ms, 64는 109 ms, 256은 456 ms였다(`results/metrics/bench_latency.csv`).
