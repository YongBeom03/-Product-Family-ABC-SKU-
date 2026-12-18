"""여러 단계에서 함께 쓰는 설정값과 그래프 스타일"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# ---- 분석 가정 (보고서에 명시) ----
ABC_CUTS = (0.70, 0.90)          # 누적 매출 70%까지 A, 90%까지 B, 나머지 C
SERVICE_BY_GRADE = {"A": 0.98, "B": 0.95, "C": 0.90}   # 등급별 목표 서비스 수준
UNIFORM_SERVICE = 0.95           # 비교용: 모든 품목에 같은 95%
LEAD_MEAN = 7.0                  # 리드타임 평균(영업일) - 데이터에 없어서 가정
LEAD_CV = 0.30                   # 리드타임 변동계수 → 표준편차 2.1일
ORDER_COVER_DAYS = 20            # 1회 주문량 Q = 일평균수요 × 20영업일(약 한 달)
HOLDING_RATE = 0.25              # 연간 재고유지비율 25%(업계 통상 20~30%)
MIN_SELL_DAYS = 20               # Year1에 20일 이상 팔린 SKU만 안전재고 계산
SEED = 42

# ---- 색상 (색각이상 검증된 팔레트 앞 3색) ----
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
GRADE_COLOR = {"A": C1, "B": C2, "C": C3}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def setup_plot():
    plt.rcParams.update({
        "font.family": "AppleGothic",       # 맥 기본 한글 폰트 (윈도우: 'Malgun Gothic')
        "axes.unicode_minus": False,
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
        "legend.frameon": False,
    })


def abc_grade(share_sorted_desc):
    """내림차순 정렬된 매출 비중 Series → A/B/C 등급 Series
    누적비중이 70% 이하이면 A, 90% 이하이면 B, 그 외 C"""
    cum = share_sorted_desc.cumsum()
    return cum.apply(lambda c: "A" if c <= ABC_CUTS[0] + 1e-9 else ("B" if c <= ABC_CUTS[1] + 1e-9 else "C"))
