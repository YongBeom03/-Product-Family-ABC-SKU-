"""분석 순서도(Flow Chart) 그림 생성 → figures/fig0_flowchart.png"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

from common import FIG, setup_plot, C1, C2, INK, INK2

setup_plot()
fig, ax = plt.subplots(figsize=(7.2, 10.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 150)
ax.axis("off")

W, H = 62, 8.2
CX = 36          # 본 흐름의 가로 중심


def box(y, title, sub, kind="step", cx=CX, w=W):
    fc = {"step": "white", "data": "#f1efe8", "key": "#e8f1fc", "end": "#e8f1fc"}[kind]
    ec = C1 if kind in ("key", "end") else INK2
    ax.add_patch(FancyBboxPatch((cx - w / 2, y - H / 2), w, H, boxstyle="round,pad=0.3,rounding_size=1.6",
                                fc=fc, ec=ec, lw=1.6 if kind in ("key", "end") else 1.0))
    ax.text(cx, y + 1.4, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
    ax.text(cx, y - 1.9, sub, ha="center", va="center", fontsize=7.6, color=INK2)


def arrow(x1, y1, x2, y2, label=None, lx=None, ly=None):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0,
                                                         shrinkA=0, shrinkB=0, mutation_scale=10))
    if label:
        ax.text(lx, ly, label, fontsize=8, color=INK, ha="center", va="center")


ys = [143, 130, 117, 104, 91, 78, 65, 52]
box(ys[0], "① 데이터 수집", "UCI Online Retail II · 2009.12~2011.12 · 1,067,371행", "data")
box(ys[1], "② 전처리 (Pandas)", "취소·반품·비상품 코드·중복 제거 → 978,417행 (24개월)")
box(ys[2], "③ Product Family 분류", "상품명 키워드 규칙 → 10개 제품군 + Other · 표본 검증")
box(ys[3], "④ 기간 분할", "Year1(09.12~10.11) 학습  /  Year2(10.12~11.11) 검증")
box(ys[4], "⑤ [1단계] 제품군 ABC 분석", "Year1 누적 매출 70% / 90% 기준 A·B·C 등급", "key")
box(ys[5], "⑥ [2단계] SKU 일별 수요 통계", "SKU × 영업일 수요 행렬 → d, σd  (대상 SKU 2,365개)")
box(ys[6], "⑦ 안전재고 · 재주문점 계산", "SS = Z·σd·√L · 등급별 Z (98/95/90%) · 확률적 리드타임", "key")
box(ys[7], "⑧ Year2 백테스트 시뮬레이션", "(s, Q) 정책 · 하루 단위 · 충족률 · 재고금액 · 품절 손실")
for a, b in zip(ys[:-1], ys[1:]):
    arrow(CX, a - H / 2 - 0.4, CX, b + H / 2 + 0.4)

# 판단(마름모)
dy = 36
ax.add_patch(Polygon([(CX, dy + 7.5), (CX + 19, dy), (CX, dy - 7.5), (CX - 19, dy)], closed=True,
                     fc="white", ec=C2, lw=1.4))
ax.text(CX, dy + 1.2, "목표 서비스 수준", ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK)
ax.text(CX, dy - 2.2, "달성했나?", ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK)
arrow(CX, ys[7] - H / 2 - 0.4, CX, dy + 7.9)

# 아니오 → 오른쪽 원인 진단 / 개선
RX, RW = 84.5, 27
box(dy, "⑨ 원인 진단", "간헐적 수요 · 계절성", cx=RX, w=RW)
box(dy + 15, "⑩ 개선안 시험", "경험분포·하이브리드·계절별", cx=RX, w=RW)
arrow(CX + 19, dy, RX - RW / 2 - 0.4, dy, "아니오", CX + 26.5, dy + 2.4)
arrow(RX, dy + H / 2 + 0.4, RX, dy + 15 - H / 2 - 0.4)
# 개선안 → ⑦로 되돌아감
ax.annotate("", (CX + W / 2 + 0.6, ys[6]), (RX, dy + 15 + H / 2 + 0.4),
            arrowprops=dict(arrowstyle="-|>", color=C2, lw=1.1, connectionstyle="angle,angleA=90,angleB=0",
                            shrinkA=0, shrinkB=0, mutation_scale=10))
ax.text((CX + W / 2 + RX) / 2, ys[6] + 2.0, "다시 계산", fontsize=7.6, color=C2, ha="center", va="center")

# 예 → 결론
box(17, "⑪ 결과 해석 · 재고 정책 제언", "제품군 우선순위 + 성수기 상향 + 간헐 수요 품목 별도 관리", "end")
arrow(CX, dy - 7.9, CX, 17 + H / 2 + 0.4, "예 / 비교 완료", CX + 9, dy - 11.5)

ax.text(2, 4, "파란 테두리 = 계획서의 2단계 핵심(제품군 ABC → SKU 안전재고), 주황 = 검증 후 개선 반복",
        fontsize=7.4, color=INK2)
ax.set_title("그림 0. 분석 및 문제 해결 순서도", fontsize=11, fontweight="bold", color=INK, pad=4)
fig.savefig(FIG / "fig0_flowchart.png")
print("saved")
