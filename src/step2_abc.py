"""
STEP 2. Product Family ABC 분석 (1단계) + SKU ABC와 비교 + 제품군 계절성/변동성
입력 : outputs/clean_sales.csv
출력 : outputs/family_abc.csv, outputs/sku_abc.csv, outputs/data_summary.csv
       figures/fig1_family_pareto.png, fig2_sku_pareto.png, fig3_family_month_heatmap.png
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from common import OUT, FIG, setup_plot, abc_grade, GRADE_COLOR, INK, INK2, C1, C2

setup_plot()
df = pd.read_csv(OUT / "clean_sales.csv", parse_dates=["InvoiceDate", "Date"],
                 dtype={"StockCode": str})
y1 = df[df["Period"] == "Y1"]   # ABC 등급은 Year1(학습 기간) 매출로만 결정

# ------------------------------------------------------------------
# 데이터 요약표 (보고서 '연구 대상 데이터 설명' 용)
# ------------------------------------------------------------------
summary = []
for p, g in df.groupby("Period"):
    summary.append({
        "기간": {"Y1": "Year1 (2009-12 ~ 2010-11, 학습)", "Y2": "Year2 (2010-12 ~ 2011-11, 검증)"}[p],
        "판매 라인 수": len(g), "송장 수": g["Invoice"].nunique(), "SKU 수": g["StockCode"].nunique(),
        "고객 수": g["Customer ID"].nunique(), "국가 수": g["Country"].nunique(),
        "영업일 수": g["Date"].nunique(), "총 판매수량": int(g["Quantity"].sum()),
        "총 매출(£)": round(g["Revenue"].sum()),
    })
pd.DataFrame(summary).to_csv(OUT / "data_summary.csv", index=False)

# ------------------------------------------------------------------
# 1단계: 제품군(Family) 단위 ABC
#   'Other'(분류 안 된 상품)는 실제 제품군이 아니므로 순위에서 빼고 별도 표시
# ------------------------------------------------------------------
fam = (y1.groupby("Family")
         .agg(Revenue=("Revenue", "sum"), SKUs=("StockCode", "nunique"), Units=("Quantity", "sum"))
         .sort_values("Revenue", ascending=False))
ranked = fam.drop(index="Other")
ranked["Share"] = ranked["Revenue"] / ranked["Revenue"].sum()
ranked["CumShare"] = ranked["Share"].cumsum()
ranked["Grade"] = abc_grade(ranked["Share"])
ranked["SKU_Share"] = ranked["SKUs"] / ranked["SKUs"].sum()
ranked.to_csv(OUT / "family_abc.csv")
print(ranked.round(3))

# Year2에서도 등급이 유지되는지(안정성) 확인
fam2 = df[(df["Period"] == "Y2") & (df["Family"] != "Other")].groupby("Family")["Revenue"].sum().sort_values(ascending=False)
grade2 = abc_grade(fam2 / fam2.sum())
print("\nY1 vs Y2 등급 비교\n", pd.DataFrame({"Y1": ranked["Grade"], "Y2": grade2}))

# 그림 1. 제품군 파레토 차트 (막대=매출 비중, 선=누적 비중)
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(ranked))
ax.bar(x, ranked["Share"], color=[GRADE_COLOR[g] for g in ranked["Grade"]], width=0.62)
ax.plot(x, ranked["CumShare"], color=INK, lw=2, marker="o", ms=5)
for xi, (s, c) in enumerate(zip(ranked["Share"], ranked["CumShare"])):
    if xi == 0:   # 첫 막대 위에는 누적선 점이 있으므로 막대 안쪽에 흰 글씨로
        ax.text(xi, s - 0.03, f"{s:.1%}", ha="center", va="top", fontsize=7.5, color="white")
    else:
        ax.text(xi, s + 0.012, f"{s:.1%}", ha="center", fontsize=7.5, color=INK2)
    if xi > 0:   # 첫 막대는 누적 = 자기 비중이라 라벨이 겹치므로 생략
        ax.text(xi, c + 0.03, f"{c:.0%}", ha="center", fontsize=7.5, color=INK)
for cut in (0.7, 0.9):
    ax.axhline(cut, color=INK2, ls="--", lw=0.8)
    ax.text(len(x) - 0.4, cut + 0.012, f"누적 {cut:.0%}", ha="right", fontsize=7.5, color=INK2)
ax.set_xticks(x, ranked.index, rotation=30, ha="right")
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_ylim(0, 1.1)
ax.set_ylabel("Year1 매출 비중")
ax.set_title("그림 1. 제품군(Product Family) ABC 파레토 차트")
handles = [plt.Rectangle((0, 0), 1, 1, color=GRADE_COLOR[g]) for g in "ABC"]
ax.legend(handles + [plt.Line2D([], [], color=INK, marker="o")],
          ["A등급", "B등급", "C등급", "누적 매출 비중"], loc="center right")
fig.savefig(FIG / "fig1_family_pareto.png")
plt.close(fig)

# ------------------------------------------------------------------
# 비교: SKU 단위 ABC (전통적 방식)
# ------------------------------------------------------------------
sku = (y1.groupby(["StockCode", "Description", "Family"])["Revenue"].sum()
         .reset_index().sort_values("Revenue", ascending=False).reset_index(drop=True))
sku["Share"] = sku["Revenue"] / sku["Revenue"].sum()
sku["CumShare"] = sku["Share"].cumsum()
sku["SKU_Grade"] = abc_grade(sku["Share"]).values
sku["Family_Grade"] = sku["Family"].map(ranked["Grade"]).fillna("-")
sku.to_csv(OUT / "sku_abc.csv", index=False)

cross = pd.crosstab(sku["Family_Grade"], sku["SKU_Grade"], margins=True)
print("\n제품군 등급 x SKU 등급 (SKU 수)\n", cross)
cross.to_csv(OUT / "family_vs_sku_grade.csv")
n = len(sku)
for g in "AB":
    k = (sku["SKU_Grade"] <= g).sum()
    print(f"SKU 상위 {k}개({k/n:.1%})가 매출 {sku['CumShare'].iloc[k-1]:.1%}")

# 그림 2. SKU 파레토 곡선
fig, ax = plt.subplots(figsize=(6.5, 3.8))
xs = np.arange(1, n + 1) / n
ax.plot(xs, sku["CumShare"], color=C1, lw=2)
for g, cut in zip("AB", (0.7, 0.9)):
    k = (sku["SKU_Grade"] <= g).sum()
    ax.plot([k / n, k / n], [0, cut], color=INK2, ls="--", lw=0.8)
    ax.plot([0, k / n], [cut, cut], color=INK2, ls="--", lw=0.8)
    ax.annotate(f"상위 {k/n:.0%} SKU({k:,}개) → 매출 {cut:.0%}", (k / n, cut),
                xytext=(k / n + 0.06, cut - 0.12), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax.xaxis.set_major_formatter(PercentFormatter(1.0))
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_xlabel("SKU 누적 비중 (매출 큰 순)")
ax.set_ylabel("누적 매출 비중")
ax.set_title(f"그림 2. SKU 단위 파레토 곡선 (Year1, SKU {n:,}개)")
fig.savefig(FIG / "fig2_sku_pareto.png")
plt.close(fig)

# ------------------------------------------------------------------
# 그림 3. 제품군 x 월 매출 히트맵 (계절성 확인) - 행별로 '연평균 대비 배수'
# ------------------------------------------------------------------
df["Month"] = df["InvoiceDate"].dt.to_period("M")
fm = df[df["Family"] != "Other"].pivot_table(index="Family", columns="Month", values="Revenue", aggfunc="sum")
fm = fm.loc[ranked.index]
idx = fm.div(fm.mean(axis=1), axis=0)          # 1.0 = 그 제품군의 월평균
fig, ax = plt.subplots(figsize=(9, 4))
im = ax.imshow(idx.values, cmap="Blues", aspect="auto", vmin=0, vmax=3)
ax.set_xticks(range(len(fm.columns)), [m.strftime("%y-%m") for m in fm.columns], rotation=90, fontsize=7)
ax.set_yticks(range(len(fm.index)), [f"{f} ({ranked.loc[f, 'Grade']})" for f in fm.index], fontsize=8)
ax.grid(False)
ax.axvline(11.5, color=C2, lw=1.5)
for i in range(idx.shape[0]):
    for j in range(idx.shape[1]):
        v = idx.values[i, j]
        if v >= 2:
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6, color="white")
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("월평균 대비 배수", fontsize=8)
ax.set_title("그림 3. 제품군별 월 매출 계절성 (각 제품군의 월평균 = 1.0, 주황선 = Year1 | Year2 경계)")
fig.savefig(FIG / "fig3_family_month_heatmap.png")
plt.close(fig)
idx.round(2).to_csv(OUT / "family_month_index.csv")
print("done step2")
