"""종목 x 주 패널 만들기: 가격, 문서, 수급, 목표가, 검색, 재무, 시장 통계를 주 마지막 거래일에 맞춰 결합"""
import numpy as np
import pandas as pd

from .config import KEY, PROCESSED, RAW
from .documents import load_documents, window_sums
from .prices import load_daily, normal_bar, price_features, week_ends, weekly_calendar

FIRST_DETAIL = pd.Timestamp("2021-01-01")   # 100종목 상세자료(수급, 목표가, 검색, 재무) 사용 시작


def sample_codes():
    return pd.read_csv(RAW / "sample100.csv", dtype={"code": str}).code.tolist()


def to_long(frame, name, dates):
    """날짜 x 종목 표에서 dates만 골라 한 열로 편다"""
    frame = frame.reindex(dates).rename_axis(index="date", columns="code")
    return frame.stack(future_stack=True).rename(name)


def investor_flow(px):
    """외국인/개인 순매수를 거래량으로 나눈 주간 수급. 당주와 최근 20일 두 가지를 쓴다."""
    flow = pd.read_parquet(RAW / "investor_flow.parquet")
    days = px.index.index
    weeks = weekly_calendar(days)
    span = week_ends(days)
    wide = {c: flow.pivot(index="date", columns="code", values=c).reindex(days).astype(float)
            for c in ("foreign", "retail", "volume")}

    # 상세 표본 100종목: marcap 시세가 정상인 날만 사용
    codes = [c for c in sample_codes() if c in px.close and c in wide["volume"]]
    part = {k: getattr(px, k)[codes] for k in ("open", "high", "low", "close", "volume", "changes")}
    ok = normal_bar(part["open"], part["high"], part["low"], part["close"], part["volume"])
    # prices.price_features와 같은 기준으로 가격이 끊긴 날을 찾는다
    cut = ((part["close"] - part["changes"] - part["close"].shift()).abs() > 0.51) | (
        part["close"].pct_change(fill_method=None).abs() > 0.305)
    use = ok & ~cut & (wide["volume"][codes] > 0)
    x = {k: v[codes].where(use) for k, v in wide.items()}
    observed = use.groupby(span).all()   # 하루라도 빠진 주의 합계는 쓰지 않는다
    week = {k: v.groupby(span).sum().where(observed) for k, v in x.items()}
    month = {k: v.rolling(20, min_periods=20).sum() for k, v in x.items()}
    # 외국인 순매수 - 개인 순매수는 거래량의 두 배까지 벌어질 수 있어 2로 나눈다
    out = pd.concat([
        to_long(week["foreign"] / week["volume"], "foreign_week", weeks),
        to_long(week["retail"] / week["volume"], "retail_week", weeks),
        to_long((week["foreign"] - week["retail"]) / week["volume"] / 2, "imbalance_week", weeks),
        to_long((month["foreign"] - month["retail"]) / month["volume"] / 2, "imbalance_20d", weeks),
    ], axis=1)

    # 위 값이 없을 때만 쓰는 보조값: 네이버 수정주가 기준 주간 외국인 순매수 비율
    naver = pd.read_parquet(RAW / "naver_price_sample.parquet")
    nv = {c: naver.pivot(index="date", columns="code", values=c).reindex(days).astype(float)
          for c in ("open", "high", "low", "close", "volume")}
    nv_ok = normal_bar(nv["open"], nv["high"], nv["low"], nv["close"], nv["volume"])
    nv_close = nv["close"].where(nv_ok)
    nv_jump = nv_close.pct_change(fill_method=None).abs() > 0.305
    good = (nv_ok.groupby(span).all() & ~nv_jump.groupby(span).any())
    cols = nv_ok.columns
    vol, frg = wide["volume"].reindex(columns=cols), wide["foreign"].reindex(columns=cols)
    complete = (vol.gt(0) & frg.notna()).groupby(span).all()
    simple = (frg.groupby(span).sum() / vol.groupby(span).sum()).where(good & complete)
    simple = to_long(simple, "flow", weeks[weeks >= FIRST_DETAIL])
    return out.join(simple, how="outer").reset_index()


def target_changes(panel):
    """같은 증권사의 목표주가 조정률. 최근 30일 상향폭과 하향폭을 각각 10%에서 자른 뒤 평균한다."""
    r = pd.read_csv(RAW / "report_targets.csv", dtype={"id": str, "code": str, "broker": str, "target": str},
                    parse_dates=["date"])
    r["price"] = pd.to_numeric(r.target.str.replace(",", ""), errors="coerce")
    r = (r[r.price > 0].sort_values(["code", "broker", "date", "id"])
         .drop_duplicates(["code", "broker", "date"], keep="last"))
    before = r.groupby(["code", "broker"])[["price", "date"]].shift()
    r["rev"] = r.price / before.price - 1
    r["before_date"] = before.date
    # 절반 아래로 내리거나 두 배 넘게 올린 값, 1년이 지난 리포트와의 비교는 뺀다
    r = r[r.rev.between(-0.5, 1) & (r.date - r.before_date).dt.days.between(1, 365)].copy()

    # 두 리포트 사이에 액면분할 같은 가격 단절이 있으면 조정률을 쓰지 않는다
    naver = pd.read_parquet(RAW / "naver_price_sample.parquet").sort_values(KEY)
    jump = naver[naver.groupby("code").close.pct_change(fill_method=None).abs() > 0.305]
    jump = {c: g.date.to_numpy() for c, g in jump.groupby("code")}
    none = np.array([], dtype="datetime64[ns]")
    r = r[[np.searchsorted(jump.get(c, none), a, side="right") == np.searchsorted(jump.get(c, none), b, side="right")
           for c, a, b in zip(r.code, r.date.to_numpy(), r.before_date.to_numpy())]]

    detail = panel[(panel.date >= FIRST_DETAIL) & panel.code.isin(naver.code.unique())]
    rows = []
    for code, g in detail.groupby("code"):
        x = r[r.code == code]
        for day in g.date:
            rev = x.rev[(x.date >= day - pd.Timedelta(days=29)) & (x.date <= day)]
            # 건수에 1을 더해 나눈다. 리포트가 한 건이면 최대 50점까지만 준다
            down = 100 * (-rev).clip(0, 0.1).sum() / (0.1 * (len(rev) + 1))
            up = 100 * rev.clip(0, 0.1).sum() / (0.1 * (len(rev) + 1))
            rows.append((code, day, len(rev), down, up))
    return pd.DataFrame(rows, columns=[*KEY, "target_n", "target_f", "target_j"])


def search_attention(px):
    """네이버 검색량: 주평균 / 직전 13주 중앙값"""
    s = pd.read_parquet(RAW / "search_index.parquet")
    weeks = weekly_calendar(px.index.index)
    s = s[s.date <= weeks[-1]].copy()
    # 마감일 뒤인 주말 검색은 다음 주에 넣는다
    s["date"] = weeks[weeks.searchsorted(s.date)]
    week = s.groupby(KEY).search_index.agg(["mean", "count"])
    week = week["mean"].where(week["count"] >= 4).unstack("code").reindex(weeks)
    usual = week.shift().rolling(13, min_periods=10).median()
    out = to_long(week / usual.where(usual > 0), "attention", weeks[weeks >= FIRST_DETAIL]).reset_index()
    return out[out.code.isin(pd.read_parquet(RAW / "naver_price_sample.parquet", columns=["code"]).code.unique())]


def operating_margin(panel):
    """분기/사업보고서 영업이익률. 접수일이 지난 공시 중 가장 최근 값만 붙인다."""
    fin = pd.read_parquet(RAW / "dart_financials.parquet").sort_values("received")
    fin["operating_margin"] = (100 * fin.op_income / fin.sales.where(fin.sales > 0)).astype(float)
    detail = panel.loc[panel.date >= FIRST_DETAIL, KEY].sort_values("date")
    return pd.merge_asof(detail, fin[["code", "received", "operating_margin"]],
                         left_on="date", right_on="received", by="code")


def market_statistics(dates):
    """금리/환율/VIX는 전일까지, 월별 자금 통계는 기준월 두 달 뒤부터 사용"""
    dates = pd.DatetimeIndex(sorted(set(dates)))
    bond = pd.read_csv(RAW / "bok_bond_yield.csv", parse_dates=["date"]).set_index("date")
    fx = pd.read_csv(RAW / "ecb_fx.csv", parse_dates=["date"]).set_index("date")
    vix = pd.read_csv(RAW / "cboe_vix.csv", parse_dates=["date"]).set_index("date")
    daily = {"spread": 100 * (bond.corporate3 - bond.treasury3), "fx": fx.KRW / fx.USD, "vix": vix.vix}
    out = pd.DataFrame({"date": dates})
    for name, s in daily.items():
        s = s.dropna().sort_index()
        # 하루 전 값과 31일 전 값. 쉬는 날이면 그 전에 마지막으로 나온 값을 쓴다
        for lag in (1, 31):
            out[f"{name}{lag}"] = s.reindex(dates - pd.Timedelta(days=lag), method="ffill").to_numpy()
    out["spread_ch"] = out.spread1 - out.spread31
    out["fx_ch"] = 100 * (out.fx1 / out.fx31 - 1)
    out["vix_ch"] = out.vix1 - out.vix31

    money = pd.read_csv(RAW / "bok_margin_deposit.csv")
    money["usable_after"] = (pd.PeriodIndex(money.month, freq="M") + 2).to_timestamp()
    money["lev"] = 100 * money.margin / money.deposit
    money["fund"] = 100 * money.unsettled / money.deposit
    money["lev_ch"], money["fund_ch"] = money.lev.diff(), money.fund.diff()
    return pd.merge_asof(out, money[["month", "usable_after", "lev", "fund", "lev_ch", "fund_ch"]],
                         left_on="date", right_on="usable_after")


def build(px=None):
    px = load_daily() if px is None else px
    panel = price_features(px)
    print(f"  시세: {panel.code.nunique():,}종목 {len(panel):,}개 종목·주")

    for part in (investor_flow(px), target_changes(panel), search_attention(px)):
        panel = panel.merge(part, on=KEY, how="left", validate="1:1")
    panel = panel.merge(operating_margin(panel), on=KEY, how="left", validate="1:1")
    panel = panel.merge(market_statistics(panel.date), on="date", how="left", validate="m:1")
    # 당주와 20일 수급이 모두 없을 때만 네이버 수정주가로 만든 보조값(flow)을 쓴다
    panel["flow_pressure"] = panel[["imbalance_week", "imbalance_20d"]].mean(axis=1).fillna(panel.flow)

    docs, label_table = load_documents()
    for kind, prefix in (("토론", "board"), ("뉴스", "news"), ("리포트", "report")):
        used = docs[(docs.kind == kind) & ~docs.held]   # 점검용으로 떼어 둔 문서는 지수에서 제외
        panel = pd.concat([panel, window_sums(panel, used, prefix)], axis=1)
    print(f"  문서: {docs.code.nunique():,}종목 {len(docs):,}건 (지수 산출 {int((~docs.held).sum()):,}건)")

    panel.to_parquet(PROCESSED / "weekly_features.parquet", index=False)
    docs.to_parquet(PROCESSED / "documents_scored.parquet", index=False)
    return panel, docs, label_table
