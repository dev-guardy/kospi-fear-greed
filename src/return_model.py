"""한 달 수익률 예측 모형 (릿지 회귀)

종속변수: 다음 시가 매수 후 한 달 순수익률 - 같은 주 종목 평균
입력    : 주 안에서 -1~+1 순위로 바꾼 변수 8개 + 최근 하락 강도와의 상호작용 2개
학습    : 2020~2021년, 한 달 뒤 가격까지 2021년 안에서 확인되는 행만 사용
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .backtest import forward_returns
from .config import KEY, MONTH, TEST
from .prices import momentum_features

INPUTS = {
    "capital": "시가총액",
    "volatility": "60일 변동성",
    "trend": "직전 한 달을 뺀 중기 수익률",
    "month_return": "최근 한 달 수익률",
    "turn_ratio": "평소 대비 거래회전율",
    "margin_recent": "최근 공시 영업이익률",
    "flow_pressure": "투자자 수급차",
    "attention": "기업 검색 관심도",
    "margin_pullback": "영업이익률 × 최근 하락 강도",
    "trend_pullback": "중기 수익률 × 최근 하락 강도",
}
PENALTIES = (0.01, 0.1, 1.0)
FOLDS = [("2021-01-01", "2021-06-01"), ("2021-06-01", "2022-01-01")]


def make_inputs(z, px):
    """지수를 산출한 종목·주만 사용. 결측은 순위의 가운데 값인 0으로 둔다."""
    x = z[z.measured].copy()
    row, col = px.index.index.get_indexer(x.date), px.close.columns.get_indexer(x.code)
    for name, frame in momentum_features(px).items():
        x[name] = frame.to_numpy(float)[row, col]
    age = (x.date - x.received).dt.days
    x["margin_recent"] = x.operating_margin.where(age.between(0, 450))
    base = list(INPUTS)[:8]
    by_week = x.groupby("date")[base]
    rank = (2 * (by_week.rank() - 0.5) / by_week.transform("count") - 1).fillna(0)
    pullback = (-rank.month_return).clip(lower=0)
    rank["margin_pullback"] = rank.margin_recent * pullback
    rank["trend_pullback"] = rank.trend * pullback
    return pd.concat([x[[*KEY, "name"]], rank], axis=1).reset_index(drop=True)


def ridge(data, penalty):
    """주마다 같은 비중을 주는 가중 릿지 회귀의 정규방정식 풀이"""
    X = data[list(INPUTS)].to_numpy(float)
    y = (data.ret - data.groupby("date").ret.transform("mean")).to_numpy()
    w = 1 / data.groupby("date").code.transform("size").to_numpy(float)
    w /= w.sum()
    center = np.einsum("i,ij->j", w, X)
    Xc = X - center
    A = np.einsum("i,ij,ik->jk", w, Xc, Xc) + penalty * np.eye(X.shape[1])
    beta = np.linalg.solve(A, np.einsum("i,ij,i->j", w, Xc, y))
    return beta, float(np.dot(w, y) - np.dot(center, beta))


def predict(data, beta, intercept):
    return np.einsum("ij,j->i", data[list(INPUTS)].to_numpy(float), beta) + intercept


def weekly_rank_ic(data, pred):
    """주별로 예측 순위와 실제 수익률 순위의 스피어만 상관을 구해 평균"""
    ic = []
    for _, g in data.assign(pred=pred).groupby("date"):
        if len(g) >= 3 and g.ret.nunique() > 1 and g.pred.nunique() > 1:
            ic.append(spearmanr(g.pred, g.ret).statistic)
    return np.mean(ic), len(ic)


def fit(inputs, tp):
    early = inputs[inputs.date < TEST]
    label = forward_returns(early[[*KEY, "name"]], tp, [MONTH], last_day=TEST)
    train = early.merge(label[[*KEY, "ret", "sell_date"]], on=KEY).dropna(subset=["ret"])
    assert train.sell_date.max() < TEST

    rows = []
    for start, stop in FOLDS:
        past = train[train.sell_date < start]
        val = train[(train.date >= start) & (train.sell_date < stop)]
        for penalty in PENALTIES:
            ic, weeks = weekly_rank_ic(val, predict(val, *ridge(past, penalty)))
            rows.append(dict(start=start, stop=stop, penalty=penalty, train_n=len(past), valid_n=len(val),
                             weeks=weeks, rank_ic=ic))
    folds = pd.DataFrame(rows)
    penalty = folds.groupby("penalty").rank_ic.mean().idxmax()
    beta, intercept = ridge(train, penalty)
    weights = pd.DataFrame({"feature": list(INPUTS), "label": list(INPUTS.values()), "beta": beta})
    info = pd.Series({"train_n": len(train), "train_weeks": train.date.nunique(), "penalty": penalty,
                      "intercept": intercept, "last_outcome": train.sell_date.max().date()})
    return beta, intercept, weights, folds, info
