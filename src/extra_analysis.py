"""상관분석, 대형 3사 연중 고저점, 주차 고정효과 회귀, 분류모형 비교"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .backtest import forward_returns
from .config import KEY, LARGE3, MONTH, START, TEST
from .prices import normal_bar

CORR_VARS = {"board_tone": "토론", "news_tone": "뉴스", "report_tone": "리포트", "foreign_week": "외국인",
             "retail_week": "개인", "rsi": "일 RSI", "weekly_rsi": "주 RSI"}
PAIRS = [("일 RSI · 주 RSI", "rsi", "weekly_rsi"),
         ("외국인 · 개인 순매수", "foreign_week", "retail_week"),
         ("뉴스 · 리포트 논조", "news_tone", "report_tone"),
         ("개인 순매수 · 일 RSI", "retail_week", "rsi"),
         ("리포트 논조 · 주 RSI", "report_tone", "weekly_rsi"),
         ("토론 · 뉴스 논조", "board_tone", "news_tone")]


def rank_correlation(z):
    """기준기간 순위상관 행렬 (두 변수가 함께 관측된 행, 최소 30개)"""
    x = z[z.measured & (z.date < TEST)]
    return x[list(CORR_VARS)].corr(method="spearman", min_periods=30).rename(index=CORR_VARS, columns=CORR_VARS)


def pair_correlation(z):
    """변수 쌍별 피어슨/스피어만 상관을 기준기간과 검증기간으로 나눠 계산"""
    rows = []
    for period, mask in (("2020-2021", z.date < TEST), ("2022-2025", z.date >= TEST)):
        x = z[z.measured & mask]
        for name, a, b in PAIRS:
            g = x[[a, b]].dropna()
            rows.append((name, period, len(g), g[a].corr(g[b]), g[a].corr(g[b], method="spearman")))
    return pd.DataFrame(rows, columns=["pair", "period", "n", "pearson", "spearman"])


def market_weekly(z):
    """VIX 변화, 20일선 상회 비율, 환율 변화율을 주당 한 행으로 정리"""
    w = z[["date", "vix_ch", "breadth", "fx_ch"]].drop_duplicates().sort_values("date")
    w["period"] = np.where(w.date < TEST, "2020-2021", "2022-2025")
    return w


def high_low_scores(z, px):
    """3사의 해마다 장중 최고가/최저가를 찾고, 그날까지 확정된 가장 최근 주간 환희 점수를 붙인다"""
    ok = normal_bar(px.open, px.high, px.low, px.close, px.volume)
    rows = []
    for code, name in LARGE3.items():
        for year in range(START.year, 2026):
            use = ok[code] & (px.index.index.year == year)
            low, high = px.low[code][use], px.high[code][use]
            rows.append((code, name, year, "저점", low.idxmin(), low.min()))
            rows.append((code, name, year, "고점", high.idxmax(), high.max()))
    ev = pd.DataFrame(rows, columns=["code", "name", "year", "side", "day", "day_price"]).sort_values("day")
    score = z.loc[z.measured, ["code", "date", "score_j"]].sort_values("date")
    # 그날 이후의 점수를 쓰지 않으려고 뒤로만 찾고, 7일 안에 없으면 비워 둔다
    return pd.merge_asof(ev, score, left_on="day", right_on="date", by="code",
                         tolerance=pd.Timedelta(days=7)).sort_values(["code", "year", "side"])


def same_week_regression(trades):
    """공포와 환희 신호가 함께 나온 주만 골라 주차 더미를 넣은 OLS"""
    # 같은 주에 산 종목끼리 비교하면 그 주 시장의 등락이 양쪽에 똑같이 들어가 상쇄된다
    both = trades.groupby("date").group.nunique()
    g = trades[trades.date.isin(both.index[both == 2])].reset_index(drop=True)
    X = pd.concat([(g.group == "공포").astype(float).rename("공포"),
                   pd.get_dummies(g.date.dt.strftime("%Y-%m-%d"), drop_first=True, dtype=float)], axis=1)
    fit = sm.OLS(g.ret, sm.add_constant(X)).fit()
    lo, hi = fit.conf_int().loc["공포"]
    pivot = g.pivot_table(index="date", columns="group", values="ret", aggfunc="mean")
    return pd.Series({"n": len(g), "weeks": len(pivot), "fear_better_weeks": int((pivot["공포"] > pivot["환희"]).sum()),
                      "beta": fit.params["공포"], "lo": lo, "hi": hi, "p": fit.pvalues["공포"]})


def classifier_comparison(z, tp):
    """한 달 뒤 코스피보다 많이 올랐는지를 맞히는 분류. 문서 의견 변수를 더했을 때 성능이 나아지는지 본다."""
    base = ["price", "behavior", "market", "range52", "turn_ratio", "attention", "operating_margin"]
    opinion = ["voice", "board_tone", "news_tone", "report_tone", "text_channels"]
    x = z[z.measured]
    y = forward_returns(x[KEY], tp, [MONTH])
    x = x.merge(y[[*KEY, "sell_date", "ret", "kospi"]], on=KEY).dropna(subset=["ret"])
    x["target"] = x.ret > x.kospi
    # 2021년 안에 매도까지 끝난 행만 학습에 쓴다
    train, test = x[x.sell_date < TEST], x[x.date >= TEST]
    rows = []
    for features, cols in (("가격·거래·시장", base), ("문서 의견 추가", base + opinion)):
        for name in ("로지스틱 회귀", "랜덤포레스트"):
            # 결측은 중앙값으로 채우고, 원래 비어 있었다는 표시도 변수로 넣는다
            fill = SimpleImputer(strategy="median", add_indicator=True)
            if name == "로지스틱 회귀":
                model = make_pipeline(fill, StandardScaler(), LogisticRegression(solver="liblinear", random_state=112))
                model.fit(train[cols], train.target)
                last = model[-1]   # 학습된 계수로 확률을 직접 계산한다
                prob = expit(np.einsum("ij,j->i", model[:-1].transform(test[cols]), last.coef_[0]) + last.intercept_[0])
            else:
                model = make_pipeline(fill, RandomForestClassifier(
                    n_estimators=180, max_depth=6, min_samples_leaf=40, max_features=0.7, random_state=112, n_jobs=4))
                prob = model.fit(train[cols], train.target).predict_proba(test[cols])[:, 1]
            rows.append((name, features, len(train), len(test), roc_auc_score(test.target, prob),
                         brier_score_loss(test.target, prob)))
    return pd.DataFrame(rows, columns=["model", "features", "train_n", "test_n", "auc", "brier"])
