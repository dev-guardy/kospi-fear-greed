"""주간 공포·환희 지수

1) 의견, 거래 행동, 가격, 시장 환경 네 성분을 -1~+1로 맞춘다.
2) 가중치 3가지 x 극단값 기준 2가지 x 반복 요건 2가지 = 12개 규칙을 2020~2021년 모의계좌로 비교한다.
3) 고른 규칙으로 전 기간 점수를 계산한다. 2022년 이후 자료는 척도와 가중치 선택에 쓰지 않는다.
"""
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import FEE, PARTS, START, TEST

SLOTS = 10   # 모의계좌의 최대 보유 종목 수


def row_mean(*columns):
    """관측된 항목만 평균 (모두 없으면 결측)"""
    return pd.concat(columns, axis=1).mean(axis=1)


def add_parts(panel):
    """네 성분 계산. 척도는 기준기간 절댓값(0 제외)의 90분위이며 ±1에서 자른다."""
    z = panel.copy()
    base = (z.date < TEST) & z.eligible
    base_week = (z.date < TEST) & ~z.date.duplicated()   # 시장 변수는 주당 한 번만
    scales = {}

    def scale(x, name, market=False):
        ref = x[base_week if market else base].dropna().abs()
        scales[name] = ref[ref > 0].quantile(0.9)
        return (x / scales[name]).clip(-1, 1)

    # 출처별 논조 = (긍정 합 - 부정 합) / (문서 수 + 2), 7일과 30일 값을 평균
    for src, n_min in (("board", 4), ("news", 2), ("report", 1)):
        enough = z[f"{src}_30_n"] >= n_min
        # 토론은 하루에 글이 몰리는 일이 많아 이틀 이상에 걸쳐 있을 때만 쓴다
        if src == "board":
            enough &= z.board_30_days >= 2
        # 분모의 2는 문서가 한두 건뿐인 주의 논조가 ±1로 튀지 않게 하는 값
        tone = {h: (z[f"{src}_{h}_positive"] - z[f"{src}_{h}_negative"]) / (z[f"{src}_{h}_n"] + 2) for h in (7, 30)}
        z[f"{src}_tone"] = row_mean(tone[7].where(z[f"{src}_7_n"] >= 2), tone[30].where(enough)).where(enough)
    z["target_tone"] = ((z.target_j - z.target_f) / 100).where(z.target_n > 0)
    # 목표주가도 리포트에서 나온 값이라 따로 세지 않고 리포트 논조와 먼저 합친다
    z["analyst_tone"] = row_mean(z.report_tone, z.target_tone)
    z["text_channels"] = z[["board_tone", "news_tone", "report_tone"]].notna().sum(axis=1)

    z["voice_raw"] = row_mean(z.board_tone, z.news_tone, z.analyst_tone)
    z["voice"] = scale(z.voice_raw, "의견")
    # 오른 날의 거래가 내린 날보다 활발하고 외국인이 개인보다 많이 사면 환희 쪽
    z["behavior"] = row_mean(scale(z.exec_j - z.exec_f, "이상 회전"), scale(z.flow_pressure, "투자자 수급"))
    z["price"] = row_mean(scale((z.rsi + z.weekly_rsi) / 100 - 1, "일·주 RSI"), 2 * z.range52 - 1)
    # 신용스프레드, 환율, VIX, 미수금은 커질수록 불안하다는 뜻이라 부호를 바꾼다
    z["market"] = row_mean(
        scale(-z.spread_ch, "신용스프레드", True), scale(-z.fx_ch, "원/달러 환율", True),
        scale(-z.vix_ch, "VIX", True), scale(z.lev_ch, "신용융자/예탁금", True),
        scale(-z.fund_ch, "미수금/예탁금", True), (2 * z.breadth - 1).clip(-1, 1))
    z["measured"] = z.eligible & z[PARTS].notna().all(axis=1) & (z.text_channels >= 1)
    return z, pd.Series(scales, name="기준값")


def candidate_weights(z):
    """균등, 의견 중심, 상관 조정(성분 간 상관이 낮아지도록 최소분산) 세 가지 가중치"""
    x = z.loc[(z.date < TEST) & z.eligible & z.measured, PARTS]
    corr = x.corr(method="spearman")
    # 기준기간이 2년뿐이라 상관계수를 15%만큼 0 쪽으로 줄이고, 한 성분의 가중치는 10~45% 안에 둔다
    shrunk = 0.85 * corr.to_numpy() + 0.15 * np.eye(4)
    fit = minimize(lambda w: w @ shrunk @ w, np.repeat(0.25, 4), bounds=[(0.10, 0.45)] * 4,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], tol=1e-11)
    return pd.DataFrame([np.repeat(0.25, 4), [0.40, 0.25, 0.25, 0.10], fit.x],
                        index=["균등", "의견 중심", "상관 조정"], columns=PARTS)


def score(z, weight, quantile, repeat):
    """가중합을 0~100점으로 환산. 방향별 기준값(95 또는 97.5분위)이 80점이 되도록 한다."""
    raw = (z[PARTS].to_numpy(float) * np.asarray(weight)).sum(axis=1)
    past = z.measured.to_numpy() & (z.date < TEST).to_numpy()
    size = np.abs(raw)
    # 공포와 환희의 기준값을 따로 구한다. 0.35보다 낮으면 약한 심리도 극단으로 잡히므로 하한을 둔다
    cut_f, cut_j = (max(0.35, np.quantile(size[past & (raw * s > 0)], quantile)) for s in (-1, 1))
    ref = np.where(raw < 0, cut_f, cut_j)
    # 0에서 기준값까지가 50~80점, 기준값에서 1까지가 80~100점
    edge = np.where(size <= ref, 30 * size / ref, 30 + 20 * (size - ref) / (1 - ref))
    joy = np.where(z.measured, 50 + np.sign(raw) * edge, np.nan)
    fear = 100 - joy

    # 네 성분 중 셋 이상, 그리고 의견과 거래 행동이 모두 같은 방향이어야 극단 신호로 인정
    votes = (z[PARTS].to_numpy() * np.sign(raw)[:, None] > 0).sum(axis=1)
    agree = (votes >= 3) & (z.voice * raw > 0).to_numpy() & (z.behavior * raw > 0).to_numpy()
    enough = (z.board_30_n + z.news_30_n + z.report_30_n).to_numpy() >= 2
    state = np.select([(fear >= 80) & agree & enough, (joy >= 80) & agree & enough], [-1, 1], 0)
    if repeat:   # 직전 2주 안에 같은 신호가 한 번 더 있어야 인정
        s = pd.DataFrame({"code": z.code, "s": state, "w": z.date.dt.to_period("W-FRI").astype("int64")})
        g = s.groupby("code", sort=False)
        again = [(g.s.shift(k) == state) & (s.w - g.w.shift(k) == k) for k in (1, 2)]
        state = np.where(again[0] | again[1], state, 0)
    group = np.select([~z.measured, state == -1, state == 1], ["자료부족", "공포", "환희"], "중립")
    return pd.DataFrame({"code": z.code, "date": z.date, "raw": raw, "votes": votes, "score_f": fear,
                         "score_j": joy, "group": group}), (cut_f, cut_j)


def mock_account(signals, tp, start, end, buy, sell):
    """원금 100을 10칸으로 나눈 모의계좌. 신호 다음 거래일 시가에 사고, 반대 신호 다음 시가에 판다."""
    column = {c: i for i, c in enumerate(tp.codes)}
    first = tp.dates.searchsorted(start)
    last = tp.dates.searchsorted(end, side="right") - 1
    s = signals[signals.date.between(start, end) & signals.group.isin([buy, sell])].copy()
    s["day"] = tp.dates.get_indexer(s.date) + 1
    s["strength"] = s.score_f if buy == "공포" else s.score_j
    # 같은 날 신호가 빈 칸보다 많으면 점수가 높은 종목부터 산다
    s = s.sort_values(["day", "strength", "code"], ascending=[True, False, True])
    by_day = {k: g for k, g in s.groupby("day")}

    cash = np.full(SLOTS, 100 / SLOTS)
    held, trades = {}, []

    def close_out(code, p, price, done):
        # 아직 팔지 않은 종목(done=False)은 평가만 하므로 매도 비용을 빼지 않는다
        ratio = price / p["open"] / (1 + FEE) * ((1 - FEE) if done else 1)
        trades.append((code, done, p["spent"] * ratio - p["spent"]))
        return p["spent"] * ratio

    for i in range(first, last + 1):
        today = by_day.get(i)
        # 매도를 먼저 처리해 그 돈으로 같은 날 다른 종목을 살 수 있게 한다
        exits = set(today.code[today.group == sell]) if today is not None else set()
        for code, p in list(held.items()):
            c = column[code]
            if tp.breaks[i, c] != tp.breaks[i - 1, c]:      # 가격 단절: 직전 평가액으로 정리하고 그 칸은 다시 쓰지 않음
                close_out(code, p, p["last"], False)
                del held[code]
            elif tp.ok[i, c] and code in exits:
                cash[p["slot"]] = close_out(code, p, tp.open[i, c], True)
                del held[code]
        if today is not None:
            for code in today.code[today.group == buy]:
                empty = np.flatnonzero(cash > 0)
                c = column[code]
                if code in held:
                    continue
                if not len(empty):
                    break
                if not (tp.ok[i, c] and tp.breaks[i, c] == tp.breaks[i - 1, c] and tp.open[i, c] > 0):
                    continue
                slot = empty[0]
                held[code] = {"slot": slot, "spent": cash[slot], "open": tp.open[i, c], "last": tp.open[i, c]}
                cash[slot] = 0
        for code, p in held.items():
            p["last"] = tp.close[i, column[code]]
    for code, p in held.items():
        close_out(code, p, p["last"], False)
    return pd.DataFrame(trades, columns=["code", "done", "pnl"])


def compare_rules(z, tp):
    """12개 규칙을 기준기간 모의계좌로 비교해 하나를 고른다.

    선택 기준: 공포 매수 계좌와 환희 매수 계좌의 수익 차이에서, 차이에 가장 크게 기여한 한 종목을 뺀 값.
    양쪽 모두 완결 거래가 5건 이상인 규칙을 먼저 보고, 그런 규칙이 없으면 12개 전체에서 고른다.
    """
    weights = candidate_weights(z)
    dev_end = TEST - pd.Timedelta(days=1)
    rows, scored = [], {}
    for (name, w), q, repeat in product(weights.iterrows(), (0.95, 0.975), (False, True)):
        rule = f"{name} / {q * 100:g} / {'2회' if repeat else '1회'}"
        signal, cuts = score(z, w.to_numpy(), q, repeat)
        fear = mock_account(signal, tp, START, dev_end, "공포", "환희")
        joy = mock_account(signal, tp, START, dev_end, "환희", "공포")
        by_code = pd.concat([fear.groupby("code").pnl.sum(), joy.groupby("code").pnl.sum()], axis=1).fillna(0)
        by_code.columns = ["f", "j"]
        gap = fear.pnl.sum() - joy.pnl.sum()
        robust = gap - max(0, (by_code.f - by_code.j).max()) if len(by_code) else gap
        rows.append(dict(rule=rule, weight=name, quantile=q, repeat=repeat, cut_f=cuts[0], cut_j=cuts[1],
                         fear_trades=int(fear.done.sum()), joy_trades=int(joy.done.sum()),
                         fear_return=fear.pnl.sum(), joy_return=joy.pnl.sum(), gap=gap, robust_gap=robust))
        scored[rule] = signal
    table = pd.DataFrame(rows)
    table["support"] = table[["fear_trades", "joy_trades"]].min(axis=1)
    usable = table[table.support >= 5]
    if len(usable):
        order = usable.sort_values(["robust_gap", "support", "rule"], ascending=[False, False, True])
    else:
        order = table.sort_values(["support", "robust_gap", "rule"], ascending=[False, False, True])
    best = order.rule.iloc[0]
    table["selected"] = table.rule == best
    return table, weights, scored[best]


def build(panel, tp):
    z, scales = add_parts(panel)
    rules, weights, best = compare_rules(z, tp)
    for c in ("raw", "votes", "score_f", "score_j", "group"):
        z[c] = best[c].to_numpy()
    return z, scales, rules, weights
