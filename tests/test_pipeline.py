"""계산 규칙 점검. 실행: pytest -q

앞부분은 작은 예시로 계산식을 확인하고, 뒷부분은 수집한 자료가 있을 때 미래 정보가 섞이지 않았는지 확인한다.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from collect.documents import CompanyFinder, clean
from src.backtest import block_bootstrap, first_weeks, forward_returns, holder_choice
from src.config import FEE, RAW, TEST
from src.prices import load_daily, normal_bar, price_features, trading_prices, wilder_rsi
from src.return_model import INPUTS, ridge

has_data = pytest.mark.skipif(not (RAW / "kospi_daily").exists(), reason="data/raw 수집 전")


def small_market(close):
    """종목 하나, 모든 날 정상 거래인 시장"""
    days = pd.bdate_range("2024-01-01", periods=len(close))
    close = np.asarray(close, float)[:, None]
    index = pd.DataFrame({"open": 100.0, "close": 100.0}, index=days)
    flat = np.ones_like(close, bool)
    return SimpleNamespace(dates=days, codes=pd.Index(["A"]), index=index, open=close.copy(), close=close,
                           ok=flat, listed=flat, breaks=np.zeros_like(close, int))


def test_buy_next_open_and_sell_at_close():
    tp = small_market([100, 110, 120, 130, 140])
    order = pd.DataFrame({"code": ["A"], "date": [tp.dates[0]], "group": ["공포"]})
    r = forward_returns(order, tp, [3]).iloc[0]
    assert r.buy_date == tp.dates[1] and r.sell_date == tp.dates[3]        # 신호 다음 날 사서 3거래일째에 판다
    assert r.ret == pytest.approx(100 * ((1 - FEE) / (1 + FEE) * 130 / 110 - 1))


def test_no_return_after_last_day():
    tp = small_market([100, 110, 120, 130, 140])
    order = pd.DataFrame({"code": ["A"], "date": [tp.dates[0]]})
    assert forward_returns(order, tp, [3], last_day=tp.dates[3]).status.iloc[0] == "만기 미도래"


def test_consecutive_signal_counts_once():
    days = pd.to_datetime(["2024-01-05", "2024-01-12", "2024-01-19", "2024-02-02"])
    panel = pd.DataFrame({"code": "A", "name": "A", "date": days, "group": ["공포"] * 4})
    assert list(first_weeks(panel, days[0], days[-1]).date) == [days[0], days[3]]     # 한 주 끊기면 새 신호


def test_holder_choice_direction():
    d = pd.DataFrame({"group": ["공포", "환희"], "buy_open": [100.0, 100.0], "sell_close": [110.0, 90.0]})
    assert (holder_choice(d).good_gap > 0).all()        # 공포 뒤 오르면 추가 매수, 환희 뒤 내리면 매도가 낫다


def test_rsi_limits():
    up = pd.DataFrame({"A": np.arange(1.0, 40)})
    assert wilder_rsi(up).iloc[-1, 0] == pytest.approx(100)
    assert wilder_rsi(up[::-1].reset_index(drop=True)).iloc[-1, 0] == pytest.approx(0)


def test_abnormal_bar_removed():
    frame = lambda v: pd.DataFrame({"A": v}, dtype=float)
    ok = normal_bar(frame([10, 10, 10]), frame([12, 12, 9]), frame([9, 9, 8]), frame([11, 11, 11]), frame([100, 0, 100]))
    assert ok.A.tolist() == [True, False, False]        # 거래량 0, 종가가 고가보다 높은 날은 제외


def test_ridge_shrinks_with_penalty():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.uniform(-1, 1, (200, len(INPUTS))), columns=list(INPUTS))
    d["date"], d["code"] = np.repeat(pd.date_range("2021-01-01", periods=10, freq="7D"), 20), "A"
    d[list(INPUTS)] -= d.groupby("date")[list(INPUTS)].transform("mean")      # 실제 입력처럼 주마다 평균 0
    d["ret"] = 3 * d.capital + rng.normal(0, 0.1, 200)
    weak, strong = ridge(d, 0.0001)[0], ridge(d, 1.0)[0]
    assert weak[0] == pytest.approx(3, abs=0.1) and abs(strong[0]) < abs(weak[0])


def test_bootstrap_interval_contains_estimate():
    rng = np.random.default_rng(1)
    weeks = pd.date_range("2022-01-07", periods=100, freq="7D")
    t = pd.DataFrame({"date": np.repeat(weeks, 2), "group": ["공포", "환희"] * 100, "ret": rng.normal(0, 5, 200)})
    b = block_bootstrap(t, weeks, n_boot=500)
    assert b.lo_ret < b.gap_ret < b.hi_ret


def test_company_name_matching():
    f = CompanyFinder(["SK", "SK하이닉스", "삼성전자", "대상"])
    assert f.find("SK하이닉스, 3분기 실적 발표") == {"SK하이닉스"}                # 긴 이름이 먼저
    assert f.find("소상공인 대상 지원 사업") == set()                          # 일반 단어로 쓰인 '대상'
    assert f.find("대상, 영업이익 20% 증가") == {"대상"}


def test_contact_removed():
    assert clean("문의 010-1234-5678 http://a.b/c 매수") == "문의 매수"


@has_data
def test_past_features_do_not_change_when_future_is_removed():
    """2022년 7월 이후 시세를 지워도 그 전 주의 가격 지표가 같아야 한다"""
    px = load_daily()
    cut = pd.Timestamp("2022-06-30")
    part = SimpleNamespace(**{k: v[:cut] for k, v in vars(px).items()})
    full, early = price_features(px), price_features(part)
    weeks = early.date[early.date < "2022-06-24"].unique()
    cols = ["rsi", "weekly_rsi", "range52", "exec_f", "exec_j", "breadth"]
    a = full[full.date.isin(weeks)].set_index(["code", "date"])[cols]
    b = early[early.date.isin(weeks)].set_index(["code", "date"])[cols]
    pd.testing.assert_frame_equal(a.loc[b.index], b, check_dtype=False)


@has_data
def test_training_outcomes_end_before_test_period():
    tp = trading_prices(load_daily())
    days = tp.dates[(tp.dates >= "2021-11-01") & (tp.dates < TEST)]
    order = pd.DataFrame({"code": "005930", "date": days})
    r = forward_returns(order, tp, [21], last_day=TEST)
    assert r.sell_date[r.status == "관측"].max() < TEST


def test_ecos_requests_again_when_response_is_empty(monkeypatch):
    """한국은행이 빈 응답을 주면 넘어가지 않고 다시 요청한다"""
    from collect import market

    class Reply:
        def __init__(self, body):
            self.json = lambda: body

    row = {"TIME": "20210511", "DATA_VALUE": "1.892"}
    replies = [{"RESULT": {"CODE": "INFO-200"}}, {"StatisticSearch": {"list_total_count": 1, "row": [row]}}]
    monkeypatch.setattr(market, "get", lambda url: Reply(replies.pop(0)))
    monkeypatch.setattr(market.time, "sleep", lambda s: None)
    got = market.ecos("817Y002", "D", "010300000", [("20210511", "20210524")])
    assert got["20210511"] == 1.892 and not replies
