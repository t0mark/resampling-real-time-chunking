"""RS-RTC 실험 환경: 정책 로딩, 시뮬레이션 환경, 비교군, 비동기 실행기, 평가."""
from pathlib import Path

# 프로젝트 루트(rs_rtc/)와 결과 폴더 경로
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
