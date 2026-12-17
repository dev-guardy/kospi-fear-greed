"""일별 시세 정제와 주간 가격 지표

모든 계산은 날짜(행) x 종목코드(열) 형태의 표로 한다.
거래정지, 액면분할처럼 가격이 이어지지 않는 구간은 수익률과 RSI 계산에서 끊는다.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .config import END, RAW, START


def load_index():
    """코스피 지수 일봉 (거래일 달력으로도 사용)"""
    index = pd.read_csv(RAW / "kospi_index.csv", parse_dates=["date"])
    return index[index.date <= END].set_index("date").sort_index()


def load_daily():
    """marcap 연도별 파일을 합쳐 항목별 wide 표로 변환"""
    index = load_index()
    files = sorted((RAW / "kospi_daily").glob("kospi_*.parquet"))
    long = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    long = long[long.date <= END]
    fields = ["open", "high", "low", "close", "volume", "changes", "stocks", "marcap", "name"]
    wide = {c: long.pivot(index="date", columns="code", values=c).reindex(index.index) for c in fields}
    return SimpleNamespace(index=index, **wide)


def week_ends(dates):
    """각 거래일이 속한 주(금요일 마감 기준)의 마지막 거래일"""
    dates = pd.DatetimeIndex(dates)
    return dates.to_series().groupby(dates.to_period("W-FRI")).transform("last")


def weekly_calendar(dates):
    """끝까지 관측된 주의 마지막 거래일만 사용한다. 2025년 마지막 주는 2026년 1월 2일에 끝나 제외된다."""
    last = week_ends(dates)
    done = dates.to_period("W-FRI").end_time.normalize() <= END
    return pd.DatetimeIndex(last[done].unique())


def normal_bar(op, hi, lo, cl, vol):
    """거래량 0, 가격 0 이하, 시가/종가가 고저 범위를 벗어난 일봉을 거른다"""
    top = np.maximum(op, cl)
    bottom = np.minimum(op, cl)
    return (vol > 0) & (lo > 0) & (op > 0) & (cl > 0) & (hi >= top) & (lo <= bottom)


def wilder_rsi(close, n=14):
    """Wilder 방식 RSI. 결측이 나오면 그 다음부터 다시 14개를 모아 계산한다."""
    diff = close.diff().to_numpy(float)
    out = np.full(diff.shape, np.nan)
    count = np.zeros(diff.shape[1])
    up = np.zeros(diff.shape[1])
    down = np.zeros(diff.shape[1])
    for i, d in enumerate(diff):
        seen = np.isfinite(d)
        gain = np.where(seen, np.maximum(d, 0), 0)
        loss = np.where(seen, np.maximum(-d, 0), 0)
        # 처음 14개는 단순평균으로 쌓고, 그 뒤에는 직전 평균 13 : 오늘 값 1로 섞는다
        warm = count < n
        up = np.where(warm, up + gain / n, ((n - 1) * up + gain) / n)
        down = np.where(warm, down + loss / n, ((n - 1) * down + loss) / n)
        # 가격이 끊긴 날에는 그동안 모은 평균과 개수를 버린다
        count = np.where(seen, np.minimum(count + 1, n), 0)
        up, down = np.where(seen, up, 0), np.where(seen, down, 0)
        total = up + down
        rsi = np.where(total > 0, 100 * up / np.where(total > 0, total, 1), 50.0)
        out[i] = np.where(count >= n, rsi, np.nan)
    return pd.DataFrame(out, index=close.index, columns=close.columns)


def price_features(px):
    """주간 가격 지표: 일/주 RSI, 20일선 상회 비율, 이상 회전율, 52주 가격 위치"""
    days = px.index.index
    weeks = weekly_calendar(days)
    span = week_ends(days)

    ok = normal_bar(px.open, px.high, px.low, px.close, px.volume)
    # 기준가(종가-전일대비)가 전일 종가와 다르거나 하루 30.5%를 넘게 움직이면 가격이 끊긴 것으로 본다
    # (가격제한폭은 30%이고, 기준가는 반올림을 감안해 0.5원 차이까지 같은 값으로 본다)
    gap = (px.close - px.changes - px.close.shift()).abs() > 0.51
    jump = px.close.pct_change(fill_method=None).abs() > 0.305
    bad = ~ok | gap | jump
    close = px.close.where(~bad)
    full_week = (~bad).groupby(span).all().reindex(weeks)

    rsi = wilder_rsi(close).reindex(weeks)
    weekly_rsi = wilder_rsi(close.reindex(pd.DatetimeIndex(span.unique()))
                            .where((~bad).groupby(span).all())).reindex(weeks)

    # 20일 이동평균을 웃도는 코스피 종목 비율 (200종목 이상 관측된 날)
    ma20 = close.rolling(20, min_periods=20).mean()
    above = (close > ma20).astype(float).where(ma20.notna())
    breadth = above.mean(axis=1).where(above.count(axis=1) >= 200).reindex(weeks)

    # 이상 회전율: 당일 회전율 / 직전 60일 중앙값, 5배에서 자름
    turn = (px.volume / px.stocks.where(px.stocks > 0)).where(~bad)
    usual = turn.shift().rolling(60, min_periods=60).median()
    turn_ratio = (turn / usual.where(usual > 0)).clip(0, 5)
    # 시장 대비 하락(상승)한 날의 크기 x 이상 회전율 = 공포(환희) 체결 강도
    excess = close.pct_change(fill_method=None).sub(px.index.close.pct_change(fill_method=None), axis=0)
    shock = {}
    for tag, sign in (("exec_f", -1), ("exec_j", 1)):
        day = (sign * excess).clip(lower=0) * turn_ratio
        observed = day.notna().groupby(span).all().reindex(weeks)
        shock[tag] = day.groupby(span).mean().reindex(weeks).where(full_week & observed)

    # 52주 가격 위치: 2020년부터 쌓은 주간 종가, 26주 이상 관측
    first = weeks[weeks >= START]
    weekly_close = px.close.where(ok).reindex(first)
    breaks = bad.cumsum().reindex(first)
    low = weekly_close.rolling(52, min_periods=26).min()
    high = weekly_close.rolling(52, min_periods=26).max()
    # 그 사이에 가격이 끊긴 적이 있으면 뺀다. 아직 52주가 안 쌓인 때에는 최근 26주만 확인한다
    same = breaks.eq(breaks.shift(25)) & (breaks.eq(breaks.shift(51)) | breaks.shift(51).isna())
    range52 = ((weekly_close - low) / (high - low).replace(0, np.nan)).where(same)

    listed = px.name.groupby(span).last().reindex(weeks)
    table = {
        "rsi": rsi, "weekly_rsi": weekly_rsi, "range52": range52.reindex(weeks),
        "turn_ratio": turn_ratio.groupby(span).mean().reindex(weeks).where(full_week),
        **shock, "full_week": full_week,
    }
    out = listed.rename_axis(index="date", columns="code").stack().rename("name").to_frame()
    for name, frame in table.items():
        values = frame.rename_axis(index="date", columns="code").stack(future_stack=True)
        out[name] = values.reindex(out.index)
    out = out.reset_index()
    out["breadth"] = out.date.map(breadth)
    out["eligible"] = out.full_week.astype(bool) & out.rsi.notna() & out.breadth.notna()
    out = out[out.date >= START].drop(columns="full_week")
    return out.sort_values(["code", "date"]).reset_index(drop=True)


def momentum_features(px):
    """수익률 모형 입력: 60일 변동성, 중기(최근 한 달 제외) 수익률, 최근 한 달 수익률, 시가총액"""
    close = px.close.where(px.volume > 0)
    prev = close.ffill().shift()
    cut = ((close - px.changes - prev).abs() > 0.51) | ((close / prev - 1).abs() > 0.305)
    # 가격이 끊길 때마다 번호가 하나씩 커진다. 두 날의 번호가 같을 때만 수익률을 계산한다
    block = cut.cumsum()
    ret = close.pct_change(fill_method=None).where(block.eq(block.shift()))
    return {
        "volatility": ret.rolling(60, min_periods=50).std().where(block.eq(block.shift(60))),
        "trend": (close.shift(21) / close.shift(126) - 1).where(block.shift(21).eq(block.shift(126))),
        "month_return": (close / close.shift(21) - 1).where(block.eq(block.shift(21))),
        "capital": px.marcap,
    }


def trading_prices(px):
    """모의거래용 가격. 거래정지일은 직전 종가로 평가하고 기준가 변경과 상장폐지는 단절로 표시한다."""
    ok = normal_bar(px.open, px.high, px.low, px.close, px.volume)
    listed = px.name.notna()
    held = px.close.where(ok).ffill()
    last = held.shift()
    reset = last.notna() & ok & (((px.close - px.changes - last).abs() > 0.51)
                                 | ((px.close / last - 1).abs() > 0.305))
    delisted = listed.shift(fill_value=False) & ~listed
    return SimpleNamespace(
        dates=px.index.index, codes=px.close.columns, index=px.index,
        open=px.open.to_numpy(float), close=held.to_numpy(float), ok=ok.to_numpy(bool),
        listed=listed.to_numpy(bool), breaks=(reset | delisted).to_numpy().cumsum(axis=0),
    )
