"""최종 매매 신호 판정

종목 신호: 공포(환희) 80점 이상 + 네 성분 중 셋 이상 동의 + 수익 전망이 같은 주 중앙값보다 높음(낮음)
강한 신호: 종목 신호가 시작된 날 코스피가 최근 63거래일 고점보다 10% 이상 낮은 경우
"""
import numpy as np

from .backtest import first_weeks, forward_returns, holder_choice
from .config import END, KEY, TEST
from .return_model import predict

HORIZONS = [5, 21, 42]   # 보유 거래일: 1주, 1개월, 2개월
DRAWDOWN = -10.0         # 강한 신호로 보는 코스피 낙폭(%)


def judge(z, inputs, beta, intercept):
    """종목·주마다 심리 조건과 수익 전망을 함께 보고 공포, 환희, 중립으로 나눈다"""
    cols = ["raw", "votes", "voice", "behavior", "score_f", "score_j", "board_30_n", "news_30_n", "report_30_n"]
    x = inputs[[*KEY, "name"]].merge(z[[*KEY, *cols]], on=KEY, validate="1:1")
    x["forecast"] = predict(inputs, beta, intercept)
    x["week_median"] = x.groupby("date").forecast.transform("median")
    x["forecast_rank"] = x.groupby("date").forecast.rank(pct=True)

    # raw는 네 성분의 가중합으로 음수면 공포 쪽이다. 의견과 거래 행동은 반드시 이 방향과 같아야 한다
    agree = (x.votes >= 3) & (x.voice * x.raw > 0) & (x.behavior * x.raw > 0)
    enough = x[["board_30_n", "news_30_n", "report_30_n"]].sum(axis=1) >= 2
    fear = agree & enough & (x.score_f >= 80)
    joy = agree & enough & (x.score_j >= 80)
    # sentiment는 심리 조건만 본 것, group은 수익 전망까지 맞은 최종 신호 (차이는 robustness.filter_steps에서 비교)
    x["sentiment"] = np.select([fear, joy], ["공포", "환희"], "중립")
    x["group"] = np.select([fear & (x.forecast > x.week_median), joy & (x.forecast < x.week_median)],
                           ["공포", "환희"], "중립")
    return x


def market_drawdown(index):
    """코스피 종가의 최근 63거래일 최고 종가 대비 하락률(%)"""
    return 100 * (index.close / index.close.rolling(63).max() - 1)


def trade_ledger(judged, tp):
    """신호가 시작된 주마다 거래 한 건을 만들고 보유기간별 수익률과 신호 날의 코스피 낙폭을 붙인다"""
    orders = first_weeks(judged, TEST, END)
    orders = orders.merge(judged[[*KEY, "score_f", "score_j", "forecast_rank"]], on=KEY, validate="1:1")
    orders["drawdown"] = market_drawdown(tp.index).reindex(orders.date).to_numpy()
    orders["strong"] = orders.drawdown <= DRAWDOWN
    return holder_choice(forward_returns(orders, tp, HORIZONS))
