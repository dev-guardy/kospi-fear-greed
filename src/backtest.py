"""신호 시작 주 찾기, 다음 시가 매수 수익률, 보유자 비교, 블록 부트스트랩"""
import numpy as np
import pandas as pd

from .config import FEE, SIDES


def first_weeks(panel, start, end):
    """같은 신호가 여러 주 이어지면 첫 주만 거래로 센다"""
    s = panel[["code", "name", "date", "group"]].sort_values(["code", "date"]).copy()
    # 주 번호가 1 차이일 때만 이어진 신호로 본다. 한 주라도 비면 새 신호로 센다
    week = s.date.dt.to_period("W-FRI").astype("int64")
    same = s.groupby("code").group.shift().eq(s.group) & (week - week.groupby(s.code).shift()).eq(1)
    return s[~same & s.date.between(start, end) & s.group.isin(SIDES)].copy()


def forward_returns(orders, tp, horizons, last_day=None):
    """신호 다음 거래일 시가에 사서 h번째 거래일 종가에 판 순수익률(%)

    last_day를 주면 그 날짜 이후 가격은 없는 것으로 본다(학습자료가 검증기간을 넘지 않게 할 때 사용).
    """
    n = len(tp.dates) if last_day is None else tp.dates.searchsorted(last_day)
    row = tp.dates.get_indexer(orders.date)
    col = tp.codes.get_indexer(orders.code)
    buy = row + 1   # 주 마감 뒤에야 신호를 알 수 있으므로 다음 거래일에 산다
    # 자료 끝을 넘는 위치는 일단 마지막 날로 두고 아래 status에서 걸러 낸다
    i = np.minimum(buy, n - 1)
    index_open, index_close = tp.index.open.to_numpy(), tp.index.close.to_numpy()
    result = []
    for h in horizons:
        sell = buy + h - 1   # 산 날이 1일째
        j = np.minimum(sell, n - 1)
        op, cl = tp.open[i, col], tp.close[j, col]
        # 앞에 적은 사유부터 적용된다. 산 날과 판 날의 breaks가 다르면 그 사이에 액면분할 등으로 가격이 끊긴 것이다
        status = np.select(
            [buy >= n, ~tp.ok[i, col] | ~(op > 0) | (tp.breaks[i, col] != tp.breaks[i - 1, col]),
             sell >= n, tp.breaks[j, col] != tp.breaks[i, col], ~tp.ok[j, col] | ~tp.listed[j, col]],
            ["진입일 미도래", "진입 불가", "만기 미도래", "가격 단절", "만기 체결 불가"], "관측")
        seen = status == "관측"
        out = orders.copy()
        out["h"], out["status"] = h, status
        out["buy_date"], out["sell_date"] = tp.dates[i], tp.dates[j]
        out["buy_open"] = op
        out["sell_close"] = np.where(seen, cl, np.nan)
        # 살 때는 비용만큼 더 내고 팔 때는 비용만큼 덜 받는다. 비교용인 코스피에는 비용을 넣지 않는다
        out["ret"] = np.where(seen, 100 * ((1 - FEE) / (1 + FEE) * cl / np.where(seen, op, 1) - 1), np.nan)
        out["kospi"] = np.where(sell < n, 100 * (index_close[j] / index_open[i] - 1), np.nan)
        result.append(out)
    return pd.concat(result, ignore_index=True)


def holder_choice(ledger):
    """주식 50, 현금 50을 가진 보유자가 같은 시가에 (a) 현금으로 더 사거나 (b) 모두 파는 경우의 평가액 비교

    good_gap은 격언대로 했을 때(공포에는 추가 매수, 환희에는 매도) 반대 선택보다 얼마나 나은지를 뜻한다.
    """
    d = ledger.copy()
    # 현금 50으로는 매수 비용을 뺀 만큼만 살 수 있고, 만기에 전부 팔 때 매도 비용이 든다
    d["buy_more"] = (50 + 50 / (1 + FEE)) * d.sell_close / d.buy_open * (1 - FEE)
    d["sell_all"] = 100 - 50 * FEE
    gap = d.buy_more - d.sell_all
    d["good_gap"] = np.where(d.group == "공포", gap, -gap)
    return d


def block_bootstrap(trades, calendar, block=5, n_boot=4000, seed=67413):
    """공포-환희 평균 수익률 차이와 이익 거래 비율 차이의 95% 구간

    주 단위 달력에서 연속 5주 블록을 복원추출한다. 같은 주에 나온 종목들은 항상 함께 뽑힌다.
    """
    t = trades.dropna(subset=["ret"]).assign(win=lambda x: 100.0 * (x.ret > 0))
    weeks = pd.DatetimeIndex(calendar)
    n = len(weeks)
    rng = np.random.default_rng(seed)
    # 시작 주를 뽑아 5주씩 이어 붙인다. 달력 끝을 넘으면 처음으로 돌아가고, 전체 길이는 원래 주 수에 맞춘다
    start = rng.integers(n, size=(n_boot, (n + block - 1) // block, 1))
    pick = ((start + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    draw = {}
    for side in SIDES:
        g = t[t.group == side].groupby("date")
        total = g[["ret", "win"]].sum().reindex(weeks, fill_value=0).to_numpy()[pick].sum(axis=1)
        count = g.size().reindex(weeks, fill_value=0).to_numpy()[pick].sum(axis=1)
        # 한쪽 신호가 한 건도 뽑히지 않은 회차는 결측으로 두고 분위수를 구할 때 뺀다
        draw[side] = total / np.where(count > 0, count, np.nan)[:, None]
    diff = draw["공포"] - draw["환희"]
    out = {}
    for k, c in enumerate(("ret", "win")):
        f, j = (t.loc[t.group == s, c].mean() for s in SIDES)
        lo, hi = np.nanquantile(diff[:, k], [0.025, 0.975])
        out.update({f"fear_{c}": f, f"joy_{c}": j, f"gap_{c}": f - j, f"lo_{c}": lo, f"hi_{c}": hi})
    return pd.Series(out)


def summary(trades, by):
    """건수, 평균, 중앙값, 이익 거래 수와 비율"""
    return trades.groupby(by).ret.agg(
        n="size", mean="mean", median="median", wins=lambda x: int((x > 0).sum()),
        win_rate=lambda x: 100 * (x > 0).mean()).reset_index()
