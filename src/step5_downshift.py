"""
STEP 5. 하향 선행 전환: 성수기가 끝나기 k영업일 전에 ROP를 연간 값으로 미리 낮추기
---------------------------------------------------------------------------
STEP 4의 ⑫(성수기만 상향 + 선행 전환)는 품절을 크게 줄였지만,
성수기에 쌓은 재고가 비수기까지 남아 1~8월 재고금액이 ②보다 £5.1만~14.3만 많았다.
원인 가설: 성수기 마지막 몇 주에 높은 ROP로 주문한 물건이 L일 뒤(= 비수기 초) 도착하고,
          한 번 주문량 Q가 20영업일치라 그 재고가 비수기까지 남는다.
시험: 성수기 ROP를 쓰는 조건에 'k영업일 뒤에도 아직 성수기일 것'을 추가한다.
      k = 0이면 ⑫와 같고, k가 클수록 성수기 끝 무렵 주문을 일찍 멈춘다.

공정 비교: 시작 재고를 모든 k에서 ⑫와 똑같이 고정한다(k가 크면 첫날 ROP가 달라지기 때문).
주의: Year2(2010.12~2011.11)에는 성수기→비수기 전환이 2010년 12월 말 한 번뿐이다.
출력 : outputs/downshift_*.csv, figures/fig9_downshift.png
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

import step4_seasonal as s4                      # STEP 4의 데이터·통계·시뮬레이터 재사용 (실행 약 5초)
from common import OUT, FIG, setup_plot, C1, C2, C3, INK, INK2

setup_plot()
T, stats = s4.T, s4.stats
idx = np.arange(T)
peak_today = s4.is_peak_today
up_ahead = peak_today[np.minimum(idx + int(s4.LEAD_MEAN), T - 1)]     # ⑫의 상향 선행 전환
rop_hi = np.maximum(stats["ROP_peak"], stats["ROP_all"]).values[:, None]
rop_lo = stats["ROP_all"].values[:, None]
q_fixed = s4.q_fixed
init = (np.where(up_ahead[0], rop_hi[:, 0], rop_lo[:, 0]) + q_fixed[:, 0])   # ⑫의 시작 재고

dates = s4.dates2
last_peak_day = dates[peak_today & (dates < "2011-01-01")].max()
print("Year2 첫 성수기의 마지막 영업일:", last_peak_day.date(),
      "| 2010년 12월 영업일 수:", int((dates < "2011-01-01").sum()))

rows, mon_inv, mon_lost, sku_off = [], {}, {}, {}
# 참고: ⑫는 '7일 뒤가 성수기인가'만 보므로, 성수기 끝나기 7영업일 전에 이미 ROP를 내린다(암묵적 k=7).
#       그래서 k ≤ 7은 ⑫와 같고, k > 7부터 의미가 있다.
for k in [0, 10, 15, 20, 25]:
    still_peak_k = peak_today[np.minimum(idx + k, T - 1)]           # k영업일 뒤에도 성수기인가
    ending_soon = peak_today & ~still_peak_k                        # 지금은 성수기인데 k일 안에 끝남
    flags = up_ahead & ~ending_soon                                 # k=0이면 ⑫와 동일
    rop = np.where(flags[None, :], rop_hi, rop_lo)
    res, lost, inv = s4.simulate(rop, q_fixed, init=init)
    name = "⑫ (k=0)" if k == 0 else f"⑬ k={k}"
    sku_off[name] = s4.simulate.inv_sku_off_value
    # 성수기 ROP를 마지막으로 쓴 날 (첫 성수기 기준)
    used = dates[flags & (dates < "2011-01-01")]
    res.update({"정책": name, "k(영업일)": k,
                "성수기 ROP 마지막 적용일": used.max().date() if len(used) else "-",
                "1~8월 평균 재고(£)": inv[(dates >= "2011-01-01") & (dates < "2011-09-01")].mean(),
                "2010.12~2011.01 손실률": lost[dates < "2011-02-01"].sum()
                / s4.dem_rev_day[dates < "2011-02-01"].sum()})
    rows.append(res)
    mon_inv[name] = inv.groupby(dates.to_period("M")).mean()
    mon_lost[name] = lost.groupby(dates.to_period("M")).sum() / s4.month_dem

# ⑭ 진단(아래) 결과 반영: 비수기 초과재고의 66%가 '가끔 팔리는' SKU에 쌓였다
#    → 성수기 상향을 안 팔린 날 75% 미만 SKU에만 적용하고, k=15 하향 선행 전환도 함께
zero_days = (s4.D1 == 0).mean(axis=1).values
steady = (zero_days < 0.75)[:, None]
k = 15
flags = up_ahead & ~(peak_today & ~peak_today[np.minimum(idx + k, T - 1)])
rop14 = np.where(flags[None, :] & steady, rop_hi, rop_lo)
init14 = np.where(up_ahead[0] & steady[:, 0], rop_hi[:, 0], rop_lo[:, 0]) + q_fixed[:, 0]
res, lost, inv = s4.simulate(rop14, q_fixed, init=init14)
name = "⑭ k=15 + 자주 팔리는 SKU만 상향"
sku_off[name] = s4.simulate.inv_sku_off_value
res.update({"정책": name, "k(영업일)": k, "성수기 ROP 마지막 적용일": "2010-12-06",
            "1~8월 평균 재고(£)": inv[(dates >= "2011-01-01") & (dates < "2011-09-01")].mean(),
            "2010.12~2011.01 손실률": lost[dates < "2011-02-01"].sum() / s4.dem_rev_day[dates < "2011-02-01"].sum()})
rows.append(res)
mon_inv[name] = inv.groupby(dates.to_period("M")).mean()
mon_lost[name] = lost.groupby(dates.to_period("M")).sum() / s4.month_dem
print(f"⑭ 상향 대상 SKU: {int(steady.sum()):,}개 / {len(steady):,}개")

# 비교 기준 ②도 같은 시작 재고 방식(자기 ROP + Q)으로 다시 계산
res2, lost2, inv2 = s4.simulate(s4.rop_fixed, q_fixed)
sku_off["②"] = s4.simulate.inv_sku_off_value
res2.update({"정책": "② 연간 고정 (기준)", "k(영업일)": None, "성수기 ROP 마지막 적용일": "-",
             "1~8월 평균 재고(£)": inv2[(dates >= "2011-01-01") & (dates < "2011-09-01")].mean(),
             "2010.12~2011.01 손실률": lost2[dates < "2011-02-01"].sum() / s4.dem_rev_day[dates < "2011-02-01"].sum()})
rows.insert(0, res2)
mon_inv["② 연간 고정 (기준)"] = inv2.groupby(dates.to_period("M")).mean()

comp = pd.DataFrame(rows).set_index("정책")
comp["같은 재고금액의 일률정책 충족률"] = np.interp(comp["평균 재고금액(£)"], s4.uni["평균 재고금액(£)"],
                                       s4.uni["수요가중 충족률(fill rate)"])
comp["효율 차이(%p)"] = (comp["충족률"] - comp["같은 재고금액의 일률정책 충족률"]) * 100
comp.to_csv(OUT / "downshift_comparison.csv")
mi = pd.DataFrame(mon_inv); mi.to_csv(OUT / "downshift_monthly_inventory.csv")
ml = pd.DataFrame(mon_lost); ml.to_csv(OUT / "downshift_monthly_lost.csv")
pd.set_option("display.width", 250)
print(comp.drop(columns=["같은 재고금액의 일률정책 충족률"]).round(4).to_string())
print((mi / 1000).round(0).to_string())
print((ml * 100).round(1).to_string())

# ------------------------------------------------------------------
# 진단: 비수기(1~8월)에 남는 초과 재고는 어떤 SKU에 있나? (⑫ − ②, SKU별)
#   Year1 '안 팔린 날 비율'(간헐 수요 정도) 구간별로 나눠 본다
# ------------------------------------------------------------------
bins = pd.cut(zero_days, [0, 0.25, 0.5, 0.75, 1.0], labels=["0~25%", "25~50%", "50~75%", "75~100%"],
              include_lowest=True)
excess12 = sku_off["⑫ (k=0)"] - sku_off["②"]
excess15 = sku_off["⑬ k=15"] - sku_off["②"]
d_off = stats["d_off"].values * s4.price                          # 비수기 하루 수요금액
diag = pd.DataFrame({"구간": bins, "⑫ 초과재고": excess12, "⑬k15 초과재고": excess15,
                     "비수기 일수요금액": d_off}).groupby("구간", observed=True).sum()
diag["SKU 수"] = pd.Series(bins).value_counts().reindex(diag.index).values
diag["⑫ 초과재고 비중"] = diag["⑫ 초과재고"] / diag["⑫ 초과재고"].sum()
diag["초과재고 소진일수(영업일)"] = diag["⑫ 초과재고"] / diag["비수기 일수요금액"]
diag.to_csv(OUT / "downshift_excess_by_intermittency.csv")
print(diag.round(2).to_string())

# ------------------------------------------------------------------
# 그림 9. 월평균 재고금액: ② vs ⑫ vs ⑬(가장 좋은 k)
# ------------------------------------------------------------------
cand = comp[comp.index.str.startswith("⑬")]
best = cand["효율 차이(%p)"].idxmax()
fig, ax = plt.subplots(figsize=(7.2, 3.6))
xm = np.arange(len(mi))
for col, c, lw in [("② 연간 고정 (기준)", "#9c9b96", 1.6), ("⑫ (k=0)", C2, 2.0), (best, C3, 2.0),
                   ("⑭ k=15 + 자주 팔리는 SKU만 상향", C1, 2.4)]:
    ax.plot(xm, mi[col] / 1000, color=c, lw=lw, marker="o", ms=4, label=col)
ax.axvspan(-0.4, 0.5, color="#f1efe8", zorder=0)
ax.axvspan(8.5, 11.4, color="#f1efe8", zorder=0)
y_lo = ax.get_ylim()[0]
ax.text(0.05, y_lo + 5, "성수기", fontsize=8, color=INK2, va="bottom", ha="center")
ax.text(10, y_lo + 5, "성수기", fontsize=8, color=INK2, va="bottom", ha="center")
ax.set_xticks(xm, [m.strftime("%Y.%m") for m in mi.index], fontsize=7.5, rotation=30)
ax.set_ylabel("월평균 보유 재고금액 (천 £)")
ax.set_title("그림 9. 하향 선행 전환과 SKU 선별 상향의 효과: 월평균 재고금액 (Year2)")
ax.legend(fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.22))
fig.savefig(FIG / "fig9_downshift.png")
plt.close(fig)
print("best:", best, "| done step5")
