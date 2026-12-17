"""결과 그림. 제목은 넣지 않고 README와 보고서의 캡션으로 설명한다."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

from .config import FEE, FIGURES, LARGE3, PARTS, SIDES
from .extra_analysis import PAIRS

FEAR, JOY, GRAY = "#007F9B", "#B8502F", "#8A9A97"
COLOR = {"공포": FEAR, "환희": JOY}
MARK = {"공포": "o", "환희": "D"}

# 도커(나눔고딕), 맥, 윈도우 순으로 설치된 한글 글꼴을 찾는다
installed = {f.name for f in font_manager.fontManager.ttflist}
for font in ("NanumGothic", "Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic"):
    if font in installed:
        plt.rcParams["font.family"] = font
        break
plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 100, "savefig.dpi": 220, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E3E8E6", "grid.linewidth": 0.7, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def correlation_heatmap(corr):
    """기준기간 투자심리 변수의 순위상관"""
    cmap = LinearSegmentedColormap.from_list("d", [FEAR, "#F3F3F0", JOY])
    fig, ax = plt.subplots(figsize=(6.4, 5))
    im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns)
    ax.set_yticks(range(len(corr)), corr.index)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    for i, row in enumerate(corr.to_numpy()):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.6 else "#222222")
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "fig01_correlation")


def correlation_periods(pairs):
    """기준기간과 검증기간의 상관이 얼마나 달라졌는지"""
    t = pairs.pivot(index="pair", columns="period", values="spearman").loc[[p[0] for p in PAIRS]]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hlines(y, t["2020-2021"], t["2022-2025"], color=GRAY, lw=2)
    ax.scatter(t["2020-2021"], y, s=55, facecolor="white", edgecolor="#444444", zorder=3, label="2020~2021")
    ax.scatter(t["2022-2025"], y, s=55, color=FEAR, zorder=3, label="2022~2025")
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_yticks(y, t.index)
    ax.invert_yaxis()
    ax.set_xlabel("스피어만 순위상관")
    ax.legend(loc="lower right")
    save(fig, "fig02_correlation_periods")


def vix_scatter(weekly):
    """VIX가 오른 주에 20일선 위 종목이 줄어드는지"""
    fig, ax = plt.subplots(figsize=(7, 4))
    for period, color, marker in (("2020-2021", JOY, "^"), ("2022-2025", FEAR, "o")):
        g = weekly[weekly.period == period]
        rho = g.vix_ch.corr(g.breadth, method="spearman")
        ax.scatter(g.vix_ch, 100 * g.breadth, s=22, alpha=0.65, color=color, marker=marker,
                   label=f"{period.replace('-', '~')} ({len(g)}주, 순위상관 {rho:+.2f})")
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_xlabel("VIX 30일 변화 (포인트)")
    ax.set_ylabel("20일 이동평균을 넘은 종목 (%)")
    ax.legend(loc="upper right")
    save(fig, "fig03_vix_breadth")


def index_parts(pair, weight):
    """두 종목의 네 성분 값"""
    names = ["투자 의견", "거래 행동", "가격", "시장 환경"]
    y = np.arange(4)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for shift, side, r in zip((-0.1, 0.1), SIDES, pair.itertuples()):
        score = r.score_f if side == "공포" else r.score_j
        ax.scatter([getattr(r, p) for p in PARTS], y + shift, s=70, color=COLOR[side], marker=MARK[side], zorder=3,
                   label=f"{r.name} ({side} {score:.1f}점)")
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_yticks(y, [f"{n} ({w:.0%})" for n, w in zip(names, weight)])
    ax.invert_yaxis()
    ax.set_xlim(-1.08, 1.08)
    ax.set_xlabel("성분 값 (-1 공포 방향, +1 환희 방향)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(fig, "fig04_index_parts")


def ridge_weights(weights):
    t = weights.sort_values("beta")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(t.label, t.beta, height=0.65, color=[FEAR if b < 0 else JOY for b in t.beta])
    for i, b in enumerate(t.beta):
        ax.text(b + (0.04 if b > 0 else -0.04), i, f"{b:+.2f}", va="center", ha="left" if b > 0 else "right", fontsize=9)
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_xlim(-2.6, 1.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("회귀계수 (입력 1단위당 %p)")
    save(fig, "fig05_ridge_weights")


def case_path(case, tp):
    """2024-09-13 신호일의 두 종목과 코스피: 다음 시가 매수 후 한 달"""
    fig, ax = plt.subplots(figsize=(7.4, 4))
    for side, r in zip(SIDES, case.itertuples()):
        i = tp.dates.get_loc(r.buy_date)
        j = tp.dates.get_loc(r.sell_date)
        close = tp.close[i:j + 1, tp.codes.get_loc(r.code)]
        # 매수 시점을 0으로 두고, 그날 종가에 팔았다면 얼마인지를 날마다 잇는다
        path = np.r_[0, 100 * ((1 - FEE) / (1 + FEE) * close / r.buy_open - 1)]
        ax.plot(path, color=COLOR[side], lw=2)
        ax.annotate(f"{r.name} {path[-1]:+.2f}%", (len(path) - 1, path[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9)
    market = np.r_[0, 100 * (tp.index.close.iloc[i:j + 1] / tp.index.open.iloc[i] - 1)]
    ax.plot(market, color=GRAY, lw=1.5, ls="--")
    ax.annotate(f"코스피 {market[-1]:+.2f}%", (len(market) - 1, market[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9)
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_xlim(0, 27)
    ax.set_xticks([0, 5, 10, 15, 21], ["매수 시가", "5일", "10일", "15일", "한 달"])
    ax.set_ylabel("누적 수익률 (%)")
    save(fig, "fig06_case_path")


def return_distribution(trades):
    """강한 신호 거래 하나하나의 한 달 수익률"""
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    for i, side in enumerate(SIDES):
        g = trades[trades.group == side].ret.sort_values()
        # 가까운 점끼리 겹치지 않게 위아래로만 조금 벌린다 (세로 위치에 의미 없음)
        bins = np.floor(g / 1.9)
        k = bins.groupby(bins).cumcount()
        ax.scatter(g, i + (k + 1) // 2 * 0.055 * np.where(k % 2, 1, -1), s=34, color=COLOR[side], marker=MARK[side],
                   alpha=0.8, edgecolor="white", lw=0.5, zorder=3)
        ax.vlines(g.mean(), i - 0.3, i + 0.3, color="black", lw=2, zorder=4)
        ax.text(60, i - 0.2, f"평균 {g.mean():+.2f}%\n중앙값 {g.median():+.2f}%\n이익 {int((g > 0).sum())}/{len(g)}건",
                va="center", fontsize=9)
    ax.axvline(0, color="#555555", lw=0.8, ls="--")
    ax.set_yticks([0, 1], [f"{s} 매수" for s in SIDES])
    ax.set_ylim(1.55, -0.55)
    ax.set_xlim(-36, 78)
    ax.set_xlabel("비용 차감 후 한 달 순수익률 (%)")
    save(fig, "fig07_return_distribution")


def high_low_heatmap(high_low):
    """대형 3사의 해마다 고점 환희 점수에서 저점 환희 점수를 뺀 값"""
    t = high_low.pivot(index=["code", "year"], columns="side", values="score_j")
    t = (t["고점"] - t["저점"]).unstack().loc[list(LARGE3)]
    cmap = LinearSegmentedColormap.from_list("s", ["#EAF4F3", FEAR])
    fig, ax = plt.subplots(figsize=(7, 2.9))
    im = ax.imshow(t, cmap=cmap, vmin=0, aspect="auto")
    ax.set_xticks(range(t.shape[1]), t.columns)
    ax.set_yticks(range(3), LARGE3.values())
    ax.grid(False)
    ax.spines[:].set_visible(False)
    for i, row in enumerate(t.to_numpy()):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:+.0f}", ha="center", va="center", color="white" if v > 36 else "#222222")
    fig.colorbar(im, ax=ax)
    save(fig, "fig08_high_low")


def bootstrap_interval(ci):
    """공포 매수와 환희 매수의 차이와 95% 구간"""
    fig, axes = plt.subplots(1, 2, figsize=(8, 1.9))
    for ax, key, title in zip(axes, ("ret", "win"), ("평균 순수익률 차이 (%p)", "이익 거래 비율 차이 (%p)")):
        gap, lo, hi = ci[f"gap_{key}"], ci[f"lo_{key}"], ci[f"hi_{key}"]
        ax.errorbar(gap, 0, xerr=[[gap - lo], [hi - gap]], fmt="o", color=FEAR, capsize=5, lw=2, ms=7)
        ax.axvline(0, color="#555555", lw=0.8, ls="--")
        ax.set_yticks([])
        ax.set_ylim(-0.6, 0.6)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{title}\n{gap:+.2f}  [{lo:+.2f}, {hi:+.2f}]", fontsize=10)
    save(fig, "fig09_bootstrap")


def horizons(table):
    """보유기간을 1주, 1개월, 2개월로 바꿨을 때"""
    labels = {5: "1주", 21: "1개월", 42: "2개월"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    for ax, col, title in zip(axes, ("mean", "win_rate"), ("평균 순수익률 (%)", "이익 거래 비율 (%)")):
        t = table.pivot(index="h", columns="group", values=col)
        y = np.arange(len(t))
        ax.hlines(y, t.min(axis=1), t.max(axis=1), color=GRAY, lw=2)
        for side in SIDES:
            ax.scatter(t[side], y, s=55, color=COLOR[side], marker=MARK[side], zorder=3, label=f"{side} 매수")
            for i, v in enumerate(t[side]):
                left = v <= t.iloc[i].min()
                ax.annotate(f"{v:+.2f}" if col == "mean" else f"{v:.1f}", (v, i), xytext=(-8 if left else 8, 0),
                            textcoords="offset points", ha="right" if left else "left", va="center", fontsize=9)
        ax.set_yticks(y, [labels[h] for h in t.index])
        ax.margins(x=0.3, y=0.15)
        ax.set_title(title, fontsize=10)
    axes[0].axvline(0, color="#555555", lw=0.8, ls="--")
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    save(fig, "fig10_horizons")


def by_condition(table):
    """시장 낙폭 조건을 적용하기 전과 후의 비교"""
    order = ["전체 종목 신호", "시장 낙폭 10% 이상 (강한 신호)", "그 밖의 시기"]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    for shift, side in zip((-0.19, 0.19), SIDES):
        t = table[table.group == side].set_index("sample").loc[order]
        ax.barh(y + shift, t["mean"], height=0.34, color=COLOR[side], label=f"{side} 매수")
        for i, (v, n) in enumerate(zip(t["mean"], t.n)):
            ax.text(v + (0.12 if v > 0 else -0.12), i + shift, f"{v:+.2f}% ({n}건)", va="center",
                    ha="left" if v > 0 else "right", fontsize=9)
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlim(-4.6, 6.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("한 달 평균 순수익률 (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    save(fig, "fig11_by_condition")


def market_condition(table):
    """낙폭 기준을 바꿨을 때의 평균 수익률과 이익 거래 비율"""
    t = table[(table.high_days == 63) & (table.drawdown >= -10)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, title in zip(axes, ("mean", "win"), ("한 달 평균 순수익률 (%)", "이익 거래 비율 (%)")):
        for side, name in zip(SIDES, ("fear", "joy")):
            ax.plot(t.drawdown, t[f"{name}_{key}"], color=COLOR[side], marker=MARK[side], lw=2, ms=7, label=f"{side} 매수")
        ax.set_xticks(t.drawdown, ["없음" if d == 0 else f"{d:g}%" for d in t.drawdown])
        ax.invert_xaxis()
        ax.set_xlabel("63거래일 고점 대비 낙폭 기준")
        ax.set_title(title, fontsize=10)
    axes[0].axhline(0, color="#555555", lw=0.8, ls="--")
    axes[0].legend(loc="upper left", frameon=False)
    save(fig, "fig12_market_condition")


def return_source(table):
    """강한 신호 수익률과 같은 기간 코스피, 같은 주 전체 종목 평균"""
    names = {"ret": "신호 종목", "peer": "같은 주 전체 종목", "kospi": "같은 기간 코스피"}
    shade = {"ret": 1.0, "peer": 0.55, "kospi": 0.3}
    fig, ax = plt.subplots(figsize=(7.4, 3))
    y, ticks, labels = 0, [], []
    for side in SIDES:
        r = table[table.group == side].iloc[0]
        for key, name in names.items():
            ax.barh(y, r[key], height=0.75, color=COLOR[side], alpha=shade[key])
            ax.text(r[key] + 0.06, y, f"{r[key]:+.2f}%", va="center", fontsize=9)
            ticks.append(y)
            labels.append(f"{side} 매수: {name}")
            y += 1
        y += 0.6
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 5.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("한 달 평균 수익률 (%)")
    save(fig, "fig13_return_source")


def signal_timeline(strong, index):
    """검증기간 코스피와 강한 신호가 나온 주"""
    close = index.close["2022":"2025"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(close, color="#444444", lw=1.2)
    for side, shift in zip(SIDES, (-1, 1)):
        n = strong[strong.group == side].groupby("date").size()
        # 공포는 지수 선 아래, 환희는 위에 찍고 점 크기로 그 주의 신호 건수를 나타낸다
        ax.scatter(n.index, close.reindex(n.index) * (1 + 0.035 * shift), s=22 + 18 * n, color=COLOR[side],
                   marker=MARK[side], alpha=0.8, edgecolor="white", lw=0.6, zorder=3, label=f"{side} 신호")
    ax.set_ylabel("코스피 종가")
    ax.legend(loc="upper left", frameon=False)
    save(fig, "fig14_signal_timeline")


def document_months(docs):
    """출처별 월간 문서 수"""
    t = docs.groupby([docs.released.dt.to_period("M"), "kind"]).size().unstack(fill_value=0)
    t = t.loc["2020-01":"2025-12"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 4.2), sharex=True)
    for ax, kind in zip(axes, ("뉴스", "토론", "리포트")):
        ax.bar(t.index.to_timestamp(), t[kind], width=24, color=GRAY)
        ax.set_ylabel(kind)
        ax.grid(axis="x", visible=False)
    save(fig, "fig15_document_months")


def index_history(z, index):
    """지수를 산출한 종목의 평균 환희 점수와 코스피"""
    mean = z[z.measured].groupby("date").score_j.mean()
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.4), sharex=True, height_ratios=[1, 1.2])
    axes[0].plot(index.close["2020":"2025"], color="#444444", lw=1.2)
    axes[0].set_ylabel("코스피 종가")
    ax = axes[1]
    ax.fill_between(mean.index, 50, mean, where=mean >= 50, interpolate=True, color=JOY, alpha=0.75, lw=0, label="환희 우세")
    ax.fill_between(mean.index, 50, mean, where=mean < 50, interpolate=True, color=FEAR, alpha=0.75, lw=0, label="공포 우세")
    ax.axhline(50, color="#555555", lw=0.8)
    ax.set_ylabel("평균 환희 점수")
    ax.legend(loc="upper right", ncol=2, frameon=False)
    for a in axes:
        a.axvline(pd.Timestamp("2022-01-01"), color="#555555", lw=0.8, ls="--")
    axes[0].text(pd.Timestamp("2021-12-15"), axes[0].get_ylim()[1] * 0.97, "기준기간", ha="right", va="top", fontsize=9)
    axes[0].text(pd.Timestamp("2022-01-20"), axes[0].get_ylim()[1] * 0.97, "검증기간", ha="left", va="top", fontsize=9)
    save(fig, "fig16_index_history")


def workflow(scope):
    """연구 절차: 자료 수집에서 검증까지"""
    n = scope.set_index("단계")
    steps = [
        ("자료 수집", "시세·지수·수급", f"{n.loc['시세 수집', '종목 수']:,}종목\n{n.loc['시세 수집', '관측 수']:,} 종목·주"),
        ("문서 판독", "토론·뉴스·리포트", f"{n.loc['문서 연결', '관측 수']:,}건\nLLM으로 판독"),
        ("주간 지수", "의견·행동·가격·시장", f"{n.loc['주간 지수 산출', '관측 수']:,} 종목·주\n규칙 12개 중 선택"),
        ("수익 전망", "릿지 회귀", "변수 10개\n기준기간 학습"),
        ("신호와 거래", "다음 날 시가 매수", f"신호 {n.loc['종목 신호', '관측 수']:,}건\n강한 신호 {n.loc['강한 신호', '관측 수']:,}건"),
        ("결과 점검", "부트스트랩 검정", "시장 국면과\n종목 심리 분해"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 2.5))
    for i, (title, sub, text) in enumerate(steps):
        tone = FEAR if i in (2, 4) else "#5E6F6C"
        ax.add_patch(FancyBboxPatch((i * 1.7, 0), 1.42, 1.5, boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor="#F4F7F6", edgecolor=tone, lw=1.2))
        ax.text(i * 1.7 + 0.71, 1.27, title, ha="center", va="center", fontsize=11, weight="bold", color="#222222")
        ax.text(i * 1.7 + 0.71, 0.98, sub, ha="center", va="center", fontsize=8.5, color="#444444")
        ax.text(i * 1.7 + 0.71, 0.42, text, ha="center", va="center", fontsize=9, color="#222222", linespacing=1.6)
        if i:
            ax.annotate("", (i * 1.7 - 0.03, 0.75), (i * 1.7 - 0.25, 0.75),
                        arrowprops={"arrowstyle": "-|>", "color": "#5E6F6C", "lw": 1.2})
    ax.annotate("", (6.52, -0.14), (0, -0.14), arrowprops={"arrowstyle": "|-|,widthA=0.3,widthB=0.3", "color": "#888888"})
    ax.text(3.26, -0.32, "지수 가중치와 회귀계수는 2020~2021년 자료로 추정해 고정", ha="center", fontsize=9, color="#444444")
    ax.annotate("", (9.92, -0.14), (6.8, -0.14), arrowprops={"arrowstyle": "|-|,widthA=0.3,widthB=0.3", "color": "#888888"})
    ax.text(8.36, -0.32, "2022~2025년 거래로 평가", ha="center", fontsize=9, color="#444444")
    ax.set_xlim(-0.05, 10)
    ax.set_ylim(-0.42, 1.55)
    ax.axis("off")
    save(fig, "fig00_workflow")
