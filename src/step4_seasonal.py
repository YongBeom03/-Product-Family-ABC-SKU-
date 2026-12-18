"""
STEP 4. 계절별(성수기/비수기) 안전재고 → Year2 백테스트
------------------------------------------------------
STEP 3에서 품절 손실이 9~11월 성수기에 비수기의 약 2배였다.
원인 가설: 1년 평균 d·σd로 정한 '고정' 재주문점(ROP)이 성수기 수요 급증을 따라가지 못한다.
검증: Year1을 성수기(9~12월)와 비수기(1~8월)로 나눠 d·σd를 따로 계산하고,
      Year2에는 날짜에 따라 해당 계절의 ROP를 적용한다.

성수기 정의 (Year1 데이터로 결정): 영업일당 매출이 연평균보다 높은 달 = 9, 10, 11, 12월
  (지수 1.07 / 1.34 / 1.74 / 1.21, 나머지 달은 0.71~0.90)

비교 정책 (모두 계획서 원안의 정규 공식 SS = Z·σd·√L, 제품군 ABC 차등 Z)
  ② 연간 고정 ROP  (STEP 3과 동일, 기준)
  ⑨ 계절별 ROP     : 그날이 속한 달이 성수기면 성수기 ROP, 아니면 비수기 ROP
  ⑩ 계절별 ROP + 선행 전환 : 주문한 물건은 L일 뒤 도착하므로, L일 뒤가 성수기면 미리 성수기 ROP 적용
  ⑪ 계절별 ROP + 선행 전환 + 계절별 주문량 Q
출력 : outputs/seasonal_*.csv, figures/fig8_seasonal_monthly.png
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import norm

from common import (OUT, FIG, setup_plot, SERVICE_BY_GRADE, LEAD_MEAN, LEAD_CV, ORDER_COVER_DAYS,
                    MIN_SELL_DAYS, SEED, C1, C2, C3, INK, INK2)

setup_plot()
PEAK_MONTHS = {9, 10, 11, 12}

df = pd.read_csv(OUT / "clean_sales.csv", parse_dates=["Date"], dtype={"StockCode": str})
sku_abc = pd.read_csv(OUT / "sku_abc.csv", dtype={"StockCode": str}).set_index("StockCode")


def daily_matrix(period):
    g = df[df["Period"] == period]
    return g.pivot_table(index="StockCode", columns="Date", values="Quantity", aggfunc="sum", fill_value=0)


# ---- STEP 3과 똑같은 대상 SKU·가정 ----
D1, D2 = daily_matrix("Y1"), daily_matrix("Y2")
sell_days = (D1 > 0).sum(axis=1)
eligible = sell_days[sell_days >= MIN_SELL_DAYS].index.intersection(D2.index)
D1, D2 = D1.loc[eligible], D2.loc[eligible]
fam_grade = sku_abc.loc[eligible, "Family_Grade"].replace("-", "B")
price = df[df["Period"] == "Y1"].groupby("StockCode")["Price"].median().loc[eligible].values
z = norm.ppf(fam_grade.map(SERVICE_BY_GRADE).values)
L, sL = LEAD_MEAN, LEAD_MEAN * LEAD_CV

# ---- STEP 3과 같은 난수 순서를 재현 → 같은 리드타임 경로(LEAD_PATH)로 공정 비교 ----
rng = np.random.default_rng(SEED)
shape, scale = 1 / LEAD_CV ** 2, LEAD_MEAN * LEAD_CV ** 2
draw_lead = lambda size: np.maximum(1, np.round(rng.gamma(shape, scale, size))).astype(int)
Ls = draw_lead(10_000)
rng.integers(0, D1.shape[1], size=(10_000, Ls.max()))          # STEP 3의 부트스트랩 추출(여기선 버림)
T = D2.shape[1]
LEAD_PATH = draw_lead((len(eligible), T))

# ------------------------------------------------------------------
# 1) 계절별 d, σd → 계절별 ROP
# ------------------------------------------------------------------
peak1 = D1.columns.month.isin(PEAK_MONTHS)
stats = pd.DataFrame(index=eligible)
for name, cols in [("all", slice(None)), ("peak", peak1), ("off", ~peak1)]:
    sub = D1.loc[:, cols]
    stats[f"d_{name}"] = sub.mean(axis=1)
    stats[f"s_{name}"] = sub.std(axis=1, ddof=1)
    stats[f"ROP_{name}"] = np.ceil(stats[f"d_{name}"] * L + z * stats[f"s_{name}"] * np.sqrt(L))
    stats[f"Q_{name}"] = np.maximum(1, np.round(stats[f"d_{name}"] * ORDER_COVER_DAYS))
stats.to_csv(OUT / "seasonal_sku_stats.csv")
print(f"SKU {len(eligible):,}개 | 성수기/비수기 일평균 수요 비(중앙값) "
      f"{(stats['d_peak'] / stats['d_off'].replace(0, np.nan)).median():.2f}배, "
      f"σd 비 {(stats['s_peak'] / stats['s_off'].replace(0, np.nan)).median():.2f}배")

# Year2 날짜별로 어느 계절 값을 쓸지 (n, T) 행렬로 만든다
dates2 = D2.columns
is_peak_today = np.asarray(dates2.month.isin(PEAK_MONTHS))
# 선행 전환: L(평균 7영업일) 뒤의 날짜가 성수기인지 본다
ahead_idx = np.minimum(np.arange(T) + int(LEAD_MEAN), T - 1)
is_peak_ahead = is_peak_today[ahead_idx]


def by_season(col, flags):
    peak_v, off_v = stats[f"{col}_peak"].values[:, None], stats[f"{col}_off"].values[:, None]
    return np.where(flags[None, :], peak_v, off_v)


rop_fixed = np.repeat(stats["ROP_all"].values[:, None], T, axis=1)
q_fixed = np.repeat(stats["Q_all"].values[:, None], T, axis=1)
policies = {
    "② 연간 고정 ROP (계획서 원안)": (rop_fixed, q_fixed),
    "⑨ 계절별 ROP": (by_season("ROP", is_peak_today), q_fixed),
    "⑩ 계절별 ROP + 선행 전환": (by_season("ROP", is_peak_ahead), q_fixed),
    "⑪ 계절별 ROP·Q + 선행 전환": (by_season("ROP", is_peak_ahead), by_season("Q", is_peak_ahead)),
    # ⑨⑩에서 비수기 ROP가 연간 값보다 낮아져 비수기 품절이 늘었다 → 비수기는 연간 ROP 유지, 성수기만 상향
    "⑫ 성수기만 상향 + 선행 전환": (np.where(is_peak_ahead[None, :],
                                       np.maximum(stats["ROP_peak"].values, stats["ROP_all"].values)[:, None],
                                       stats["ROP_all"].values[:, None]), q_fixed),
}


# ------------------------------------------------------------------
# 2) 시뮬레이터: STEP 3과 같고, ROP·Q가 날짜마다 바뀔 수 있다는 점만 다름
# ------------------------------------------------------------------
def simulate(rop, Q, init=None):
    n = rop.shape[0]
    D2v = D2.values
    on_hand = rop[:, 0] + Q[:, 0] if init is None else init.copy()   # 시작 재고 (STEP 5에서 고정용)
    pipeline = np.zeros((n, T + LEAD_PATH.max() + 1))
    sold = np.zeros(n); inv_sum = np.zeros(n); stockout_days = np.zeros(n)
    lost_by_day = np.zeros(T); inv_by_day = np.zeros(T)
    offseason = np.asarray((dates2 >= "2011-01-01") & (dates2 < "2011-09-01"))
    inv_sku_off = np.zeros(n)                                   # SKU별 1~8월 재고 합 (STEP 5 진단용)
    for t in range(T):
        on_hand = on_hand + pipeline[:, t]
        dt = D2v[:, t]
        s = np.minimum(on_hand, dt)
        lost_by_day[t] = ((dt - s) * price).sum()
        sold += s
        stockout_days += (dt > s)
        on_hand = on_hand - s
        inv_sum += on_hand
        inv_by_day[t] = (on_hand * price).sum()
        if offseason[t]:
            inv_sku_off += on_hand
        position = on_hand + pipeline[:, t + 1:].sum(axis=1)
        r, q = rop[:, t], Q[:, t]
        k = np.where(position <= r, np.floor((r - position) / q) + 1, 0)
        pipeline[np.arange(n), t + LEAD_PATH[:, t]] += k * q
    simulate.inv_sku_off_value = inv_sku_off / offseason.sum() * price   # SKU별 1~8월 평균 재고금액
    demand = D2v.sum(axis=1)
    dem_rev = (demand * price).sum()
    return {
        "충족률": (sold * price).sum() / dem_rev,
        "품절 없는 판매일 비율": (1 - stockout_days / np.maximum((D2v > 0).sum(axis=1), 1)).mean(),
        "평균 재고금액(£)": (inv_sum / T * price).sum(),
        "품절 손실매출(£)": ((demand - sold) * price).sum(),
    }, pd.Series(lost_by_day, index=dates2), pd.Series(inv_by_day, index=dates2)


rows, monthly_lost, monthly_inv = [], {}, {}
dem_rev_day = pd.Series((D2.values * price[:, None]).sum(axis=0), index=dates2)
month_dem = dem_rev_day.groupby(dates2.to_period("M")).sum()
for name, (rop, Q) in policies.items():
    res, lost, inv = simulate(rop, Q)
    res["정책"] = name
    rows.append(res)
    monthly_lost[name] = lost.groupby(dates2.to_period("M")).sum() / month_dem
    monthly_inv[name] = inv.groupby(dates2.to_period("M")).mean()

comp = pd.DataFrame(rows).set_index("정책")
# 효율 비교 기준: STEP 3의 일률 서비스 수준(정규) 곡선에서 같은 재고금액일 때 충족률
sens = pd.read_csv(OUT / "sensitivity.csv")
uni = sens[sens["method"] == "N"].sort_values("평균 재고금액(£)")
comp["같은 재고금액의 일률정책 충족률"] = np.interp(comp["평균 재고금액(£)"], uni["평균 재고금액(£)"],
                                       uni["수요가중 충족률(fill rate)"])
comp["효율 차이(%p)"] = (comp["충족률"] - comp["같은 재고금액의 일률정책 충족률"]) * 100
comp.to_csv(OUT / "seasonal_comparison.csv")
ml = pd.DataFrame(monthly_lost); ml.to_csv(OUT / "seasonal_monthly_lost.csv")
mi = pd.DataFrame(monthly_inv); mi.to_csv(OUT / "seasonal_monthly_inventory.csv")
pd.set_option("display.width", 220)
print(comp.round(4).to_string())
print((ml * 100).round(1).to_string())
print((mi / 1000).round(0).to_string())

# 성수기 / 비수기별 요약
season = pd.Series(np.where(ml.index.month.isin(PEAK_MONTHS), "성수기(9~12월)", "비수기(1~8월)"), index=ml.index)
lost_abs = pd.DataFrame({k: v * month_dem for k, v in monthly_lost.items()})
summ = (lost_abs.groupby(season).sum() / month_dem.groupby(season).sum().values[:, None])
summ.to_csv(OUT / "seasonal_by_season.csv")
print((summ * 100).round(1).to_string())

# ------------------------------------------------------------------
# 그림 8. 월별 품절 손실 비율: 연간 고정 ROP vs 계절별 ROP+선행 전환
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 3.8))
xm = np.arange(len(ml))
w = 0.38
w = 0.27
a, b, c = "② 연간 고정 ROP (계획서 원안)", "⑩ 계절별 ROP + 선행 전환", "⑫ 성수기만 상향 + 선행 전환"
ax.axvspan(-0.5, 0.5, color="#f1efe8", zorder=0)
ax.axvspan(8.5, 11.5, color="#f1efe8", zorder=0)
ax.bar(xm - w, ml[a], w, color="#b7b6b0", label=a)
ax.bar(xm, ml[b], w, color=C2, label=b)
ax.bar(xm + w, ml[c], w, color=C1, label=c)
ax.text(10, 0.235, "성수기", ha="center", fontsize=8, color=INK2)
ax.text(0, 0.235, "성수기", ha="center", fontsize=8, color=INK2)
ax.set_xticks(xm, [m.strftime("%Y.%m") for m in ml.index], fontsize=7.5, rotation=30)
ax.set_yticks(np.arange(0, 0.26, 0.05))
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_ylim(0, 0.25)
ax.set_ylabel("그 달 수요 중 품절로 놓친 비율")
ax.set_title("그림 8. 계절별 안전재고 적용 전후 월별 품절 손실 (Year2)")
ax.legend(fontsize=7.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.22))
fig.savefig(FIG / "fig8_seasonal_monthly.png")
plt.close(fig)
print("done step4")
