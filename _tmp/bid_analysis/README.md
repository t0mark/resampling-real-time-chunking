# RS-RTC 연구 재정립: BID 분석

## 파이프라인

| 단계 | 내용 | 상태 | 문서 |
|---|---|---|---|
| 1 | 논문 및 기초 개념 정립 | 완료 (2026-12-07 세션) | `01_concepts.md`, `02_paper_review.md` |
| 2 | BID 문제점 분석 | 6개 과제 오프라인 분석 완료 | `03_bid_problems.md`, `04_code_comparison.md`, `05_problem_analysis.md` |
| 3 | 해결 방법 고려 (비용 함수 재선택 포함) | 미착수 | |
| 4 | 실험 | 미착수 | |

## 문서

- `01_concepts.md`: 비동기 chunk 실행의 구간 구분, 일관성·연속성·반응성, 비용 함수의 두 성분(조건과 선호), RTC·BID·RS-RTC 정식화, 이론적 위치, 합의한 연구 축, 정정한 이해
- `02_paper_review.md`: BID 원 논문 정독(§1), RTC 논문의 BID 변형·그림 5 수치·지연 비교(§2)
- `03_bid_problems.md`: 문제점 가설 P1~P5, 관련 기존 결과, 검증 계획, 다음 단계 질문
- `04_code_comparison.md`: 저자 공식 코드(`reference/bid_diffusion/`) vs 저자 이식본 vs 우리 BID 대조, negative 항 index 버그, index 0 가중치 문제, 워크스페이스 BID 수정과 재평가 결과(§4)
- `05_problem_analysis.md`: BID 문제점 6개의 과제별 판정 (fresh 후보 기반 반응성 지표, 6개 과제)
- `diag/`: 후보 수집·선택 규칙·분석·과제 간 요약 스크립트, GPU 컨테이너 환경 구성 (`setup_env.sh`), 결과 `diag/out/{task}/analysis/`, `diag/out/cross_task.txt`
- `assets/rtc_fig5/`: RTC 그림 5 이미지와 벡터 좌표 추출 스크립트

## 이 세션의 핵심 결론

1. 기여의 중심을 NPU가 아니라 **재샘플링**에 둔다. "순전파만으로 RTC 효과"는 BID로도 가능하다고 RTC 논문이 직접 썼다.
2. BID 원본은 **지연을 다루지 않는다.** 지연 상황의 BID는 RTC 논문이 후방 항을 RTC soft mask cost로 바꾼 변형이고, 우리 BID도 이 변형이다.
3. RTC 논문(Kinetix)에서 BID는 d ≤ 1에서 RTC와 비슷하고, d ≥ 2에서 0.04~0.075 낮다. 이는 보정 효과의 약 절반이다.
4. 현재 비용 함수에는 **확정 구간(조건)과 미실행 겹침 구간(선호)**이 섞여 있다. N이나 λ를 조절하기 전에 비용 함수를 다시 정해야 하고, 그 근거로 BID 원본의 문제점을 먼저 분석한다.

## 다음 세션 시작점

1. `01_concepts.md` §3~§5와 `03_bid_problems.md`를 읽는다.
2. `04_code_comparison.md` §3을 읽고, `03_bid_problems.md` §3의 2번(P1 오래된 기준)부터 진행한다.
3. 작업 기록은 `_tmp/history.md`에 남긴다.
