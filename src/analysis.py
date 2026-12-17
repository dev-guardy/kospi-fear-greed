"""분석 전체: 주간 패널 -> 지수 -> 회귀 -> 신호 -> 모의거래 -> 점검 -> 표와 그림"""
import time

import pandas as pd

from . import extra_analysis as extra
from . import figures, return_model, robustness, sentiment_index, signals, weekly_panel
from .backtest import block_bootstrap, forward_returns, summary
from .config import FEE, KEY, MONTH, PROCESSED, TABLES, TEST
from .prices import load_daily, trading_prices

CASE_DAY = pd.Timestamp("2024-09-13")
CASE_CODES = ["004430", "016610"]   # 송원산업, DB금융투자


def save(table, name, index=False):
    table.to_csv(TABLES / f"{name}.csv", index=index, encoding="utf-8-sig")


def run():
    """발표자료와 보고서에 나오는 표와 그림을 모두 만든다"""
    began = time.time()

    print("[분석 1/7] 시세와 주간 패널")
    px = load_daily()
    panel, docs, label_table = weekly_panel.build(px)
    tp = trading_prices(px)

    print("[분석 2/7] 12개 규칙 비교와 공포·환희 지수")
    z, scales, rules, weights = sentiment_index.build(panel, tp)
    best = rules[rules.selected].iloc[0]
    print(f"  선택: {best.rule}")
    z.to_parquet(PROCESSED / "weekly_index.parquet", index=False)

    print("[분석 3/7] 한 달 수익률 릿지 회귀")
    inputs = return_model.make_inputs(z, px)
    beta, intercept, ridge_table, folds, info = return_model.fit(inputs, tp)
    print(f"  학습 {info.train_n:,}개 종목·주, 정규화 계수 {info.penalty}")

    print("[분석 4/7] 신호 판정과 모의거래")
    judged = signals.judge(z, inputs, beta, intercept)
    ledger = signals.trade_ledger(judged, tp)
    # 한 달 보유가 주 결과. 한 달 뒤 매도 가격까지 확인되는 거래만 센다
    month = ledger[(ledger.h == MONTH) & (ledger.status == "관측")]
    strong = month[month.strong]
    # 신호가 없던 주도 들어 있는 달력이라야 부트스트랩에서 신호가 드문 시기까지 반영된다
    calendar = z.loc[z.date >= TEST, "date"].drop_duplicates().sort_values()
    interval = pd.DataFrame({"강한 신호": block_bootstrap(strong, calendar),
                             "전체 종목 신호": block_bootstrap(month, calendar)})
    horizon = summary(ledger[ledger.strong & (ledger.status == "관측")], ["h", "group"])
    condition = pd.concat([
        summary(month, ["group"]).assign(sample="전체 종목 신호"),
        summary(strong, ["group"]).assign(sample="시장 낙폭 10% 이상 (강한 신호)"),
        summary(month[~month.strong], ["group"]).assign(sample="그 밖의 시기")])
    yearly = summary(strong.assign(year=strong.date.dt.year), ["year", "group"])
    holder = strong.groupby("group").good_gap.agg(n="size", better=lambda x: int((x > 0).sum()), median="median")

    # 발표자료 사례: 같은 날 두 종목을 샀다고 가정
    case = judged[(judged.date == CASE_DAY) & judged.code.isin(CASE_CODES)].sort_values("code")
    case = forward_returns(case[[*KEY, "name", "score_f", "score_j", "forecast_rank", "group"]], tp, [MONTH])
    case_parts = z[(z.date == CASE_DAY) & z.code.isin(CASE_CODES)].sort_values("code")

    print("[분석 5/7] 상관분석, 고정효과 회귀, 분류모형")
    corr = extra.rank_correlation(z)
    pairs = extra.pair_correlation(z)
    weekly = extra.market_weekly(z)
    high_low = extra.high_low_scores(z, px)
    regression = pd.DataFrame({"강한 신호": extra.same_week_regression(strong),
                               "전체 종목 신호": extra.same_week_regression(month)})
    classifiers = extra.classifier_comparison(z, tp)

    print("[분석 6/7] 기준을 바꾼 점검")
    conditions = robustness.market_condition(month, tp.index)
    steps = robustness.filter_steps(judged, tp, calendar)
    relative, decomposed = robustness.relative_returns(month, z, tp, calendar)
    settings = robustness.other_settings(judged, strong, tp)
    weeks = robustness.signal_weeks(strong)
    timing = robustness.market_timing(z, tp.index)
    high_low_parts = robustness.high_low_parts(high_low, z)
    quality = robustness.label_quality(docs, label_table)

    print("[분석 7/7] 표와 그림 저장")
    measured = z[z.measured]
    test = measured[measured.date >= TEST]
    scope = pd.DataFrame([
        ("시세 수집", z.code.nunique(), len(z), "종목·주"),
        ("문서 연결", docs.code.nunique(), len(docs), "문서"),
        ("주간 지수 산출", measured.code.nunique(), len(measured), "종목·주"),
        ("검증기 지수 산출", test.code.nunique(), len(test), "종목·주"),
        ("종목 신호", month.code.nunique(), len(month), "거래"),
        ("강한 신호", strong.code.nunique(), len(strong), "거래")], columns=["단계", "종목 수", "관측 수", "단위"])
    doc_table = docs.groupby("kind").agg(문서=("id", "size"), 종목=("code", "nunique"),
                                         시작=("released", "min"), 끝=("released", "max")).reset_index()
    for table, name in [(scope, "01_sample_scope"), (doc_table, "02_documents"), (rules, "05_rule_selection"),
                        (pairs, "07_correlation_pairs"), (ridge_table, "08_ridge_weights"), (folds, "09_ridge_folds"),
                        (ledger, "10_trade_ledger"), (horizon, "12_horizons"), (condition, "13_by_condition"),
                        (yearly, "14_by_year"), (high_low, "16_high_low"), (classifiers, "18_classifiers"),
                        (conditions, "21_market_condition"), (steps, "22_filter_steps"), (relative, "23_relative_returns"),
                        (settings, "24_other_settings"), (weeks, "25_signal_weeks"), (high_low_parts, "26_high_low_parts"),
                        (quality, "27_label_quality"), (timing, "30_market_timing")]:
        save(table, name)
    for table, name in [(label_table, "03_label_scores"), (scales, "04_scales"), (corr, "06_correlation"),
                        (interval, "11_bootstrap"), (holder, "15_holder_choice"), (regression, "17_same_week_regression"),
                        (weights, "29_candidate_weights")]:
        save(table, name, index=True)
    save(case_parts[[*KEY, "name", "board_tone", "news_tone", "analyst_tone", "voice_raw", "voice", "behavior", "price",
                     "market", "raw", "votes", "score_f", "score_j", "news_7_n", "news_7_positive", "news_7_negative",
                     "news_30_n", "news_30_positive", "news_30_negative", "board_30_n", "lev", "month", "vix1", "vix31",
                     "vix_ch"]], "19_case_index")
    save(case, "20_case_returns")

    figures.correlation_heatmap(corr)
    figures.correlation_periods(pairs)
    figures.vix_scatter(weekly)
    figures.index_parts(case_parts, weights.loc[best.weight])
    figures.ridge_weights(ridge_table)
    figures.case_path(case, tp)
    figures.return_distribution(strong)
    figures.high_low_heatmap(high_low)
    figures.bootstrap_interval(interval["강한 신호"])
    figures.horizons(horizon)
    figures.by_condition(condition)
    figures.market_condition(conditions)
    figures.return_source(decomposed)
    figures.signal_timeline(strong, tp.index)
    figures.document_months(docs)
    figures.index_history(z, tp.index)
    figures.workflow(scope)

    print(f"\n강한 신호 {strong.code.nunique()}종목 {len(strong)}건, 한 달 보유 (비용 매수·매도 각 {FEE:.2%})")
    print(summary(strong, ["group"]).round(2).to_string(index=False))
    print(f"분석 완료 ({time.time() - began:.0f}초). 결과: results/tables, results/figures")

