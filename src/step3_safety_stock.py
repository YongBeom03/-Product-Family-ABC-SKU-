"""
STEP 3. SKU 안전재고 계산(2단계) → 민감도 분석 → Year2 실제 수요로 백테스트
-------------------------------------------------------------------------
핵심 아이디어
  * 안전재고·재주문점은 Year1 데이터만으로 계산한다 (미래를 모른다고 가정)
  * 그 정책을 Year2의 '실제' 일별 수요에 적용해 재고를 하루씩 시뮬레이션한다
  * 그러면 "목표 서비스 수준 98%"가 실제로 달성되는지 검증할 수 있다

계산 방법 3가지
  N  (계획서 원안) SS = Z·σd·√L                     리드타임 고정 가정
  NL (리드타임 변동 반영) SS = Z·√(L·σd² + d²·σL²)
  E  (경험분포) Year1 일별 수요를 무작위로 뽑아 '리드타임 동안 수요'를 1만 번 모의 →
     그 분포의 Z분위수를 재주문점으로 사용 (정규분포 가정이 필요 없음)

출력 : outputs/sku_policy.csv, outputs/sensitivity.csv, outputs/backtest_*.csv
       figures/fig4~fig6
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import norm

from common import (OUT, FIG, setup_plot, SERVICE_BY_GRADE, UNIFORM_SERVICE, LEAD_MEAN, LEAD_CV,
                    ORDER_COVER_DAYS, HOLDING_RATE, MIN_SELL_DAYS, SEED, GRADE_COLOR,
                    C1, C2, C3, INK, INK2)

setup_plot()
rng = np.random.default_rng(SEED)
df = pd.read_csv(OUT / "clean_sales.csv", parse_dates=["Date"], dtype={"StockCode": str})
sku_abc = pd.read_csv(OUT / "sku_abc.csv", dtype={"StockCode": str}).set_index("StockCode")


# ------------------------------------------------------------------
# 1) SKU x 영업일 '일별 수요' 행렬 만들기 (안 팔린 날 = 0)
#    영업일 = 그 기간에 거래가 한 건이라도 있었던 날 (이 회사는 토요일 휴무)
# ------------------------------------------------------------------
def daily_matrix(period):
    g = df[df["Period"] == period]
    m = g.pivot_table(index="StockCode", columns="Date", values="Quantity", aggfunc="sum", fill_value=0)
    return m


D1, D2 = daily_matrix("Y1"), daily_matrix("Y2")
sell_days = (D1 > 0).sum(axis=1)
eligible = sell_days[sell_days >= MIN_SELL_DAYS].index.intersection(D2.index)
D1, D2 = D1.loc[eligible], D2.loc[eligible]
print(f"안전재고 대상 SKU: {len(eligible):,}개 (Year1 {MIN_SELL_DAYS}일 이상 판매 & Year2에도 판매)")
print(f"  → Year1 매출의 {sku_abc.loc[eligible, 'Revenue'].sum() / sku_abc['Revenue'].sum():.1%} 차지")

pol = pd.DataFrame(index=eligible)
pol["Description"] = sku_abc.loc[eligible, "Description"]
pol["Family"] = sku_abc.loc[eligible, "Family"]
pol["Family_Grade"] = sku_abc.loc[eligible, "Family_Grade"].replace("-", "B")  # Other → 중간(B) 취급
pol["SKU_Grade"] = sku_abc.loc[eligible, "SKU_Grade"]
price = df[df["Period"] == "Y1"].groupby("StockCode")["Price"].median()   # 대표 단가(중앙값)
pol["Price"] = price.loc[eligible]
pol["d_mean"] = D1.mean(axis=1)                 # 일평균 수요 d
pol["d_std"] = D1.std(axis=1, ddof=1)           # 일일 수요 표준편차 σd
pol["CV"] = pol["d_std"] / pol["d_mean"]         # 변동계수 (XYZ 분석용)
pol["ZeroDays"] = (D1 == 0).mean(axis=1)         # 안 팔린 날의 비율 (간헐적 수요 정도)
pol["Q"] = np.maximum(1, np.round(pol["d_mean"] * ORDER_COVER_DAYS))
L, sL = LEAD_MEAN, LEAD_MEAN * LEAD_CV

# 리드타임 분포: 감마분포(평균 7일, 표준편차 2.1일), 정수 영업일로 반올림, 최소 1일
shape, scale = 1 / LEAD_CV ** 2, LEAD_MEAN * LEAD_CV ** 2


def draw_lead(size):
    return np.maximum(1, np.round(rng.gamma(shape, scale, size))).astype(int)


# ------------------------------------------------------------------
# 2) 경험분포(E) 방식용: 리드타임 동안 수요(LTD)를 SKU마다 10,000번 모의
#    Year1의 하루 수요들을 복원추출해 L일치를 더한다 (부트스트랩)
# ------------------------------------------------------------------
N_BOOT = 10_000
Ls = draw_lead(N_BOOT)
maxL = Ls.max()
D1v = D1.values
picks = rng.integers(0, D1v.shape[1], size=(N_BOOT, maxL))
mask = np.arange(maxL)[None, :] < Ls[:, None]                       # L일까지만 더함
LTD = np.stack([(D1v[i][picks] * mask).sum(axis=1) for i in range(len(D1v))])  # (SKU, N_BOOT)


def reorder_points(service, method):
    """service: 목표 서비스 수준(스칼라 또는 SKU별 배열) → 재주문점 ROP(배열)"""
    service = np.broadcast_to(np.asarray(service, dtype=float), (len(pol),))
    z = norm.ppf(service)
    d, s = pol["d_mean"].values, pol["d_std"].values
    if method == "N":
        ss = z * s * np.sqrt(L)
    elif method == "NL":
        ss = z * np.sqrt(L * s ** 2 + d ** 2 * sL ** 2)
    elif method == "E":
        rop = np.array([np.quantile(LTD[i], service[i]) for i in range(len(pol))])
        return np.ceil(rop)
    return np.ceil(d * L + np.maximum(ss, 0))


# ------------------------------------------------------------------
# 3) Year2 백테스트 시뮬레이터 (모든 SKU를 한꺼번에 벡터 계산)
#    (s, Q) 정책: 재고위치(보유+주문중)가 ROP 이하로 떨어지면 Q개 단위로 주문
#    품절 시 못 판 수요는 사라진다(lost sales) - 이커머스에서 고객이 다른 곳에서 사는 상황
# ------------------------------------------------------------------
D2v = D2.values
T = D2v.shape[1]
LEAD_PATH = draw_lead((len(pol), T))       # 모든 정책이 '같은 리드타임 운'을 쓰도록 미리 뽑아둠


def simulate(rop):
    n = len(rop)
    Q = pol["Q"].values
    on_hand = rop + Q                          # 시작 재고 = ROP + Q
    pipeline = np.zeros((n, T + LEAD_PATH.max() + 1))
    sold = np.zeros(n); demand = D2v.sum(axis=1); inv_sum = np.zeros(n)
    stockout_days = np.zeros(n); demand_days = (D2v > 0).sum(axis=1)
    lost_by_day = np.zeros(T)                                  # 날짜별 품절 손실매출(월별 분석용)
    for t in range(T):
        on_hand = on_hand + pipeline[:, t]                     # 입고
        dt = D2v[:, t]
        s = np.minimum(on_hand, dt)
        lost_by_day[t] = ((dt - s) * pol["Price"].values).sum()
        sold += s
        stockout_days += (dt > s)                              # 수요를 다 못 채운 날
        on_hand = on_hand - s
        inv_sum += on_hand
        position = on_hand + pipeline[:, t + 1:].sum(axis=1)   # 재고위치
        need = position <= rop
        k = np.where(need, np.floor((rop - position) / Q) + 1, 0)   # ROP 위로 올라갈 만큼 Q 묶음 주문
        arrive = t + LEAD_PATH[:, t]
        pipeline[np.arange(n), arrive] += k * Q
    price_v = pol["Price"].values
    simulate.lost_by_day = pd.Series(lost_by_day, index=D2.columns)   # 마지막 실행의 날짜별 손실
    return pd.DataFrame({
        "fill_rate": sold / np.maximum(demand, 1),
        "instock_rate": 1 - stockout_days / np.maximum(demand_days, 1),
        "avg_inv_value": inv_sum / T * price_v,
        "lost_revenue": (demand - sold) * price_v,
        "demand_revenue": demand * price_v,
    }, index=pol.index)


def summarize(res, label):
    return {
        "정책": label,
        "수요가중 충족률(fill rate)": res["fill_rate"].mul(res["demand_revenue"]).sum() / res["demand_revenue"].sum(),
        "품절 없는 판매일 비율(평균)": res["instock_rate"].mean(),
        "평균 재고금액(£)": res["avg_inv_value"].sum(),
        "연 재고유지비(£)": res["avg_inv_value"].sum() * HOLDING_RATE,
        "품절 손실매출(£)": res["lost_revenue"].sum(),
    }


# ------------------------------------------------------------------
# 4) 민감도 분석: 모든 SKU에 같은 서비스 수준을 80% → 99.5%로 바꾸며
#    (a) 안전재고 금액(공식상)  (b) Year2 실제 충족률·재고금액(백테스트)
# ------------------------------------------------------------------
levels = [0.80, 0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995]
rows = []
for m in ["N", "NL", "E"]:
    for sl in levels:
        rop = reorder_points(sl, m)
        ss_units = np.maximum(rop - pol["d_mean"].values * L, 0)
        res = simulate(rop)
        r = summarize(res, f"{m}-{sl}")
        r.update({"method": m, "service": sl, "SS금액(£)": (ss_units * pol["Price"]).sum()})
        rows.append(r)
        print(f"{m} {sl:.3f}  SS £{r['SS금액(£)']:>9,.0f}  fill {r['수요가중 충족률(fill rate)']:.3f}  "
              f"instock {r['품절 없는 판매일 비율(평균)']:.3f}  inv £{r['평균 재고금액(£)']:,.0f}")
sens = pd.DataFrame(rows)
sens.to_csv(OUT / "sensitivity.csv", index=False)

# ------------------------------------------------------------------
# 5) 정책 비교: 일률 95% vs 제품군 ABC 차등 vs SKU ABC 차등 (+ 계산법별)
# ------------------------------------------------------------------
svc_fam = pol["Family_Grade"].map(SERVICE_BY_GRADE).values
svc_sku = pol["SKU_Grade"].map(SERVICE_BY_GRADE).values
# 2단계 하이브리드: 제품군 등급(행) x SKU 등급(열) 매트릭스
#   계획서의 'Top-Down 2단계'를 그대로 살리되, 제품군 안에서도 SKU 등급으로 한 번 더 나눈다
HYBRID = {"A": {"A": 0.98, "B": 0.97, "C": 0.90},
          "B": {"A": 0.97, "B": 0.95, "C": 0.90},
          "C": {"A": 0.95, "B": 0.90, "C": 0.85}}
svc_hyb = np.array([HYBRID[f][s] for f, s in zip(pol["Family_Grade"], pol["SKU_Grade"])])
policies = {
    "① 일률 95% (정규·L고정)": (UNIFORM_SERVICE, "N"),
    "② 제품군 ABC 차등 (정규·L고정) = 계획서 원안": (svc_fam, "N"),
    "③ SKU ABC 차등 (정규·L고정)": (svc_sku, "N"),
    "④ 제품군 ABC 차등 + 리드타임 변동 반영": (svc_fam, "NL"),
    "⑤ 제품군 ABC 차등 + 경험분포": (svc_fam, "E"),
    "⑥ SKU ABC 차등 + 경험분포": (svc_sku, "E"),
    "⑦ 2단계 하이브리드 (정규·L고정)": (svc_hyb, "N"),
    "⑧ 2단계 하이브리드 + 경험분포": (svc_hyb, "E"),
}
comp, detail, monthly = [], {}, {}
for name, (svc, m) in policies.items():
    rop = reorder_points(svc, m)
    res = simulate(rop)
    monthly[name] = simulate.lost_by_day.groupby(simulate.lost_by_day.index.to_period("M")).sum()
    res["target"] = svc
    detail[name] = res
    s = summarize(res, name)
    s["SS금액(£)"] = (np.maximum(rop - pol["d_mean"].values * L, 0) * pol["Price"]).sum()
    comp.append(s)
comp = pd.DataFrame(comp)
# 효율 지표: 같은 재고금액을 '일률 서비스 수준(정규)'에 썼다면 충족률이 얼마였을지 보간 → 그 차이
uni = sens[sens["method"] == "N"].sort_values("평균 재고금액(£)")
comp["같은 재고금액의 일률정책 충족률"] = np.interp(comp["평균 재고금액(£)"], uni["평균 재고금액(£)"],
                                       uni["수요가중 충족률(fill rate)"])
comp["효율 차이(%p)"] = (comp["수요가중 충족률(fill rate)"] - comp["같은 재고금액의 일률정책 충족률"]) * 100
comp.to_csv(OUT / "policy_comparison.csv", index=False)

# 월별 품절 손실: 손실매출 / 그 달의 수요매출
D2rev = pd.Series((D2v * pol["Price"].values[:, None]).sum(axis=0), index=D2.columns)
month_demand = D2rev.groupby(D2rev.index.to_period("M")).sum()
mon = pd.DataFrame({k: v / month_demand for k, v in monthly.items()})
mon.insert(0, "수요매출(£)", month_demand.round())
mon.to_csv(OUT / "monthly_lost_share.csv")
print("\n월별 손실매출 비율\n", mon[["수요매출(£)", "② 제품군 ABC 차등 (정규·L고정) = 계획서 원안",
                                 "⑤ 제품군 ABC 차등 + 경험분포"]].round(3))
pd.set_option("display.width", 200)
print(comp.round(3).to_string())

# 등급별로 '목표 vs 실제' (계획서 원안 ②, 개선안 ⑤)
gap = []
for name in ["① 일률 95% (정규·L고정)", "② 제품군 ABC 차등 (정규·L고정) = 계획서 원안",
             "⑤ 제품군 ABC 차등 + 경험분포", "⑦ 2단계 하이브리드 (정규·L고정)"]:
    r = detail[name].join(pol[["Family_Grade"]])
    for g, gg in r.groupby("Family_Grade"):
        gap.append({"정책": name, "제품군 등급": g, "목표 서비스": SERVICE_BY_GRADE[g], "SKU 수": len(gg),
                    "품절 없는 판매일 비율": gg["instock_rate"].mean(),
                    "충족률": gg["fill_rate"].mul(gg["demand_revenue"]).sum() / gg["demand_revenue"].sum()})
gap = pd.DataFrame(gap)
gap.to_csv(OUT / "target_vs_actual.csv", index=False)
print(gap.round(3))

# 정규분포 가정이 깨지는 SKU 진단: 간헐적 수요 (안 팔린 날 비율) 구간별 달성률
base = detail["② 제품군 ABC 차등 (정규·L고정) = 계획서 원안"].join(pol[["ZeroDays", "CV"]])
emp = detail["⑤ 제품군 ABC 차등 + 경험분포"]
bins = [0, 0.25, 0.5, 0.75, 1.0]
base["zero_bin"] = pd.cut(base["ZeroDays"], bins, labels=["0~25%", "25~50%", "50~75%", "75~100%"])
base["instock_E"] = emp["instock_rate"]
diag = base.groupby("zero_bin", observed=True).agg(SKU수=("instock_rate", "size"),
                                                   정규_품절없는날=("instock_rate", "mean"),
                                                   경험분포_품절없는날=("instock_E", "mean"))
diag.to_csv(OUT / "intermittency_diag.csv")
print(diag.round(3))

pol.assign(ROP_plan=reorder_points(svc_fam, "N"), ROP_emp=reorder_points(svc_fam, "E")) \
   .to_csv(OUT / "sku_policy.csv")

# ------------------------------------------------------------------
# 그림 4. 민감도: 서비스 수준 ↑ → 안전재고 금액 (공식 기준, 지수적 증가)
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for m, c, lab in [("N", C1, "정규·L고정 (계획서 원안)"), ("NL", C2, "정규 + 리드타임 변동"), ("E", C3, "경험분포(부트스트랩)")]:
    s = sens[sens["method"] == m]
    ax.plot(s["service"], s["SS금액(£)"] / 1000, color=c, lw=2, marker="o", ms=5, label=lab)
ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
ax.set_xlabel("목표 서비스 수준 (모든 SKU 동일)")
ax.set_ylabel("안전재고 금액 (천 £)")
ax.set_title("그림 4. 목표 서비스 수준에 따른 안전재고 금액 민감도")
ax.legend(title=None)
fig.savefig(FIG / "fig4_sensitivity_ss.png")
plt.close(fig)

# 그림 5. 재고금액 vs 실제 충족률 (효율 곡선) + 정책 점
fig, ax = plt.subplots(figsize=(7, 4.3))
for m, c, lab in [("N", C1, "정규·L고정"), ("NL", C2, "정규 + 리드타임 변동"), ("E", C3, "경험분포")]:
    s = sens[sens["method"] == m]
    ax.plot(s["평균 재고금액(£)"] / 1000, s["수요가중 충족률(fill rate)"], color=c, lw=2, marker="o", ms=4,
            label=f"일률 서비스 수준 80→99.5% ({lab})")
mark = {"① 일률 95% (정규·L고정)": "s", "② 제품군 ABC 차등 (정규·L고정) = 계획서 원안": "D",
        "③ SKU ABC 차등 (정규·L고정)": "^", "④ 제품군 ABC 차등 + 리드타임 변동 반영": "h",
        "⑤ 제품군 ABC 차등 + 경험분포": "P", "⑥ SKU ABC 차등 + 경험분포": "X",
        "⑦ 2단계 하이브리드 (정규·L고정)": "v", "⑧ 2단계 하이브리드 + 경험분포": "*"}
for _, r in comp.iterrows():
    if r["정책"] in mark:
        ax.scatter(r["평균 재고금액(£)"] / 1000, r["수요가중 충족률(fill rate)"], marker=mark[r["정책"]],
                   s=110 if mark[r["정책"]] == "*" else 60, color=INK, zorder=5, edgecolor="white", linewidth=1)
        # 점이 몰려 있는 ①②③⑦은 라벨을 서로 다른 방향으로 빼고 가는 선으로 연결
        off = {"①": (-24, -14), "⑦": (12, -32), "③": (-22, 14), "②": (22, -14), "④": (30, -2),
               "⑧": (-18, 10), "⑥": (8, -14), "⑤": (8, -14)}[r["정책"][:1]]
        ax.annotate(r["정책"][:1], (r["평균 재고금액(£)"] / 1000, r["수요가중 충족률(fill rate)"]),
                    xytext=off, textcoords="offset points", fontsize=9, color=INK, ha="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=0, shrinkB=4))
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Year2 평균 보유 재고금액 (천 £)")
ax.set_ylabel("Year2 실제 수요 충족률 (매출 가중)")
ax.set_title("그림 5. 재고 투자 대비 실제 충족률 (Year2 백테스트)")
ax.legend(loc="lower right", fontsize=7.5)
fig.savefig(FIG / "fig5_frontier.png")
plt.close(fig)

# 그림 6. 등급별 목표 vs 실제 '품절 없는 판매일 비율'
fig, ax = plt.subplots(figsize=(6.5, 3.6))
w = 0.26
xg = np.arange(3)
g2 = gap[gap["정책"].str.startswith("②")].set_index("제품군 등급").loc[list("ABC")]
g5 = gap[gap["정책"].str.startswith("⑤")].set_index("제품군 등급").loc[list("ABC")]
ax.bar(xg - w, g2["목표 서비스"], w, color="#cde2fb", label="목표 서비스 수준")
ax.bar(xg, g2["품절 없는 판매일 비율"], w, color=C1, label="② 계획서 원안(정규) 실제")
ax.bar(xg + w, g5["품절 없는 판매일 비율"], w, color=C3, label="⑤ 경험분포 실제")
for i in range(3):
    for dx, v in [(-w, g2["목표 서비스"].iloc[i]), (0, g2["품절 없는 판매일 비율"].iloc[i]), (w, g5["품절 없는 판매일 비율"].iloc[i])]:
        ax.text(i + dx, v + 0.004, f"{v:.1%}", ha="center", fontsize=7, color=INK2)
ax.set_xticks(xg, [f"{g}등급 제품군" for g in "ABC"])
ax.set_ylim(0.75, 1.02)
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_ylabel("품절 없이 판매한 날의 비율")
ax.set_title("그림 6. 목표 서비스 수준 vs Year2 실제 달성")
ax.legend(fontsize=7.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.12))
fig.savefig(FIG / "fig6_target_vs_actual.png")
plt.close(fig)

# 그림 7. 월별 품절 손실매출 비율 (계획서 원안 ②) + 월 수요매출
fig, ax = plt.subplots(figsize=(7, 3.6))
key = "② 제품군 ABC 차등 (정규·L고정) = 계획서 원안"
xm = np.arange(len(mon))
ax.bar(xm, mon[key], color=[C2 if m.month in (9, 10, 11, 12) else "#b7b6b0" for m in mon.index], width=0.62)
for i, v in enumerate(mon[key]):
    ax.text(i, v + 0.004, f"{v:.0%}", ha="center", fontsize=7.5, color=INK2)
ax.set_xticks(xm, [m.strftime("%Y.%m") for m in mon.index], fontsize=7.5, rotation=30)
ax.set_yticks(np.arange(0, 0.25, 0.05))
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_ylabel("그 달 수요 중 품절로 놓친 비율 (매출 기준)")
ax.set_title("그림 7. Year2 월별 품절 손실 비율 (계획서 원안 ②, 주황 = 9~12월 성수기)")
fig.savefig(FIG / "fig7_monthly_lost.png")
plt.close(fig)
print("done step3")
