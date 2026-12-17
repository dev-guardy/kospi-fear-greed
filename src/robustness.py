"""결과 점검: 어떤 조건이 성과를 만들었는지, 기준을 바꿔도 결과가 유지되는지 확인"""
import numpy as np
import pandas as pd

from .backtest import block_bootstrap, forward_returns
from .config import FEE, KEY, MONTH, SIDES, TEST
from .signals import DRAWDOWN, market_drawdown, trade_ledger


def compare(trades, value="ret"):
    """공포와 환희의 건수, 평균, 중앙값, 이익 비율과 두 집단의 차이를 한 줄로 정리"""
    row = {}
    for side, key in zip(SIDES, ("fear", "joy")):
        r = trades.loc[trades.group == side, value]
        row.update({f"{key}_n": len(r), f"{key}_mean": r.mean(), f"{key}_median": r.median(),
                    f"{key}_win": 100 * (r > 0).mean() if len(r) else np.nan})
    row["gap_mean"] = row["fear_mean"] - row["joy_mean"]
    row["gap_win"] = row["fear_win"] - row["joy_win"]
    return row


def market_condition(month, index):
    """시장 낙폭 기준(0~-12.5%)과 고점 산정 기간(42~252거래일)을 바꿔 본다"""
    rows = []
    for days, cuts in ((63, (0, -2.5, -5, -7.5, -10, -12.5)), (42, (-10,)), (126, (-10,)), (252, (-10,))):
        down = (100 * (index.close / index.close.rolling(days, min_periods=20).max() - 1)).reindex(month.date).to_numpy()
        # 기준 0%는 조건을 걸지 않은 것과 같다
        for cut in cuts:
            rows.append({"high_days": days, "drawdown": cut, **compare(month[down <= cut])})
    return pd.DataFrame(rows)


def filter_steps(judged, tp, calendar):
    """심리 점수, 수익 전망, 시장 낙폭 조건을 하나씩 더했을 때의 변화"""
    rows = []
    for name, column in (("심리", "sentiment"), ("심리 + 전망", "group")):
        led = trade_ledger(judged.assign(group=judged[column]), tp)
        led = led[(led.h == MONTH) & (led.status == "관측")]
        for suffix, part in (("", led), (" + 시장 낙폭", led[led.strong])):
            ci = block_bootstrap(part, calendar)
            rows.append({"step": name + suffix, **compare(part), **ci[["lo_ret", "hi_ret", "lo_win", "hi_win"]]})
    return pd.DataFrame(rows)


def relative_returns(month, z, tp, calendar):
    """같은 기간 코스피, 그리고 같은 주에 지수를 산출한 모든 종목의 평균과 비교"""
    everyone = forward_returns(z.loc[z.measured & (z.date >= TEST), KEY], tp, [MONTH])
    peers = everyone[everyone.status == "관측"].groupby("date").ret.mean()
    t = month.assign(peer=month.date.map(peers))
    t["over_kospi"] = t.ret - t.kospi
    t["over_peer"] = t.ret - t.peer
    rows = []
    for name, part in (("강한 신호", t[t.strong]), ("전체 종목 신호", t)):
        for value in ("ret", "over_kospi", "over_peer"):
            # block_bootstrap이 ret 열을 읽으므로 비교할 값을 그 자리에 넣는다
            ci = block_bootstrap(part.assign(ret=part[value]), calendar)
            rows.append({"sample": name, "value": value, **compare(part, value), **ci[["lo_ret", "hi_ret"]]})
    strong = t[t.strong].groupby("group")[["ret", "kospi", "peer"]].mean().reset_index()
    return pd.DataFrame(rows), strong


def market_timing(z, index):
    """주마다 전 종목 환희 점수를 평균해, 50점 아래(공포 우세)인 주와 아닌 주의 한 달 뒤 코스피를 비교"""
    mean = z[z.measured & (z.date >= TEST)].groupby("date").score_j.mean()
    later = 100 * (index.close.shift(-MONTH) / index.open.shift(-1) - 1)        # 다음 거래일 시가 -> 21거래일째 종가
    w = pd.DataFrame({"score": mean, "ret": later.reindex(mean.index),
                      "drawdown": market_drawdown(index).reindex(mean.index)}).dropna().reset_index()
    w["group"] = np.where(w.score < 50, "공포", "환희")
    rows = []
    for name, part in (("검증기간 전체", w), ("코스피 낙폭 10% 이상", w[w.drawdown <= DRAWDOWN])):
        ci = block_bootstrap(part, w.date)
        rows.append({"weeks": name, **compare(part), **ci[["lo_ret", "hi_ret", "lo_win", "hi_win"]]})
    return pd.DataFrame(rows)


def other_settings(judged, strong, tp):
    """점수 기준, 거래비용, 극단 거래 제외"""
    rows = []
    # 점수 기준만 바꾸고 나머지 조건은 signals.judge와 같게 둔다
    agree = (judged.votes >= 3) & (judged.voice * judged.raw > 0) & (judged.behavior * judged.raw > 0)
    agree &= judged[["board_30_n", "news_30_n", "report_30_n"]].sum(axis=1) >= 2
    for cut in (75, 77.5, 80, 82.5, 85):
        side = np.select([agree & (judged.score_f >= cut) & (judged.forecast > judged.week_median),
                          agree & (judged.score_j >= cut) & (judged.forecast < judged.week_median)], SIDES, "중립")
        led = trade_ledger(judged.assign(group=side), tp)
        led = led[(led.h == MONTH) & (led.status == "관측") & led.strong]
        rows.append({"check": "신호 점수 기준", "setting": f"{cut:g}점", **compare(led)})
    ratio = strong.sell_close / strong.buy_open
    for fee in (0, FEE, 0.003, 0.005):
        rows.append({"check": "거래비용(편도)", "setting": f"{fee:.2%}",
                     **compare(strong.assign(ret=100 * ((1 - fee) / (1 + fee) * ratio - 1)))})
    top = [strong[strong.group == s].ret.idxmax() for s in SIDES]
    low = [strong[strong.group == s].ret.idxmin() for s in SIDES]
    rows.append({"check": "극단 거래 제외", "setting": "집단별 최고 1건", **compare(strong.drop(top))})
    rows.append({"check": "극단 거래 제외", "setting": "집단별 최고·최저 1건", **compare(strong.drop(top + low))})
    return pd.DataFrame(rows)


def signal_weeks(strong):
    """강한 신호가 나온 주와 그 주의 건수"""
    return strong.groupby(["date", "group"]).size().unstack(fill_value=0).reset_index()


def high_low_parts(high_low, z):
    """고점과 저점의 차이가 가격 성분 때문인지 보려고 성분별로도 비교"""
    cols = ["voice", "behavior", "price", "market"]
    t = high_low.merge(z[[*KEY, *cols]], on=KEY, how="left")
    # 의견 중심 가중치 40:25:25:10에서 가격 25를 빼고 나머지로 다시 나눈다
    t["가격 제외 가중합"] = (0.40 * t.voice + 0.25 * t.behavior + 0.10 * t.market) / 0.75
    rows = []
    for c, name in [("score_j", "환희 점수"), ("가격 제외 가중합", "가격 제외 가중합"), ("voice", "투자 의견"),
                    ("behavior", "거래 행동"), ("price", "가격"), ("market", "시장 환경")]:
        w = t.pivot(index=["code", "year"], columns="side", values=c)
        rows.append((name, len(w), int((w["고점"] > w["저점"]).sum()), w["저점"].mean(), w["고점"].mean()))
    return pd.DataFrame(rows, columns=["item", "pairs", "high_greater", "low_mean", "high_mean"])


def label_quality(docs, table):
    """환산표를 만들 때 쓰지 않은 문서(검증기간 또는 점검용)에서 직접 점수와 환산 점수를 비교"""
    d = docs[docs.label.notna() & docs.llm_positive.notna()]
    d = d[(d.date >= TEST) | d.held].merge(table[["negative", "positive"]].reset_index(), on=["kind", "label"],
                                           suffixes=("", "_table"))
    d["direct"] = d.llm_positive - d.llm_negative
    d["converted"] = d.positive_table - d.negative_table
    rows = []
    for kind, g in [*d.groupby("kind"), ("전체", d)]:
        # 긍정과 부정의 차이가 20점이 안 되면 중립으로 본다
        same = np.sign(g.direct.where(g.direct.abs() >= 20, 0)) == np.sign(g.converted.where(g.converted.abs() >= 20, 0))
        rows.append((kind, len(g), g.direct.corr(g.converted), g.direct.corr(g.converted, method="spearman"),
                     (g.direct - g.converted).abs().mean(), 100 * same.mean()))
    return pd.DataFrame(rows, columns=["kind", "n", "pearson", "spearman", "mae", "same_direction"])
