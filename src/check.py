"""다시 계산한 표를 발표자료에 실린 숫자와 대조"""
import pandas as pd

from .config import TABLES


def table(name):
    """앞 번호로 결과표를 찾아 읽는다"""
    return pd.read_csv(next(TABLES.glob(f"{name}_*.csv")))


def expected():
    """(발표자료 쪽, 항목, 발표자료 값, 다시 계산한 값, 소수 자리)"""
    scope = table("01").set_index("단계")
    docs = table("02").set_index("kind")
    pair = table("07").set_index(["pair", "period"]).spearman
    # csv에서 읽으면 종목코드 앞의 0이 빠진다: 4430 송원산업, 16610 DB금융투자
    case = table("19").set_index("code")
    beta = table("08").set_index("feature").beta
    ret = table("20").set_index("code")
    ci = table("11").set_index("Unnamed: 0")["강한 신호"]
    h = table("12").set_index(["h", "group"])
    hold = table("15").set_index("group")
    hl = table("16").pivot(index=["name", "year"], columns="side", values="score_j")
    rules = table("05").set_index("rule")
    rows = []
    for page, step, stocks, count in [
            (3, "시세 수집", 1018, 294698), (3, "문서 연결", 853, 105789), (3, "주간 지수 산출", 575, 43026),
            (3, "검증기 지수 산출", 526, 31153), (3, "종목 신호", 200, 712), (3, "강한 신호", 66, 92)]:
        rows += [(page, f"{step} 종목 수", stocks, scope.loc[step, "종목 수"], 0),
                 (page, f"{step} 관측 수", count, scope.loc[step, "관측 수"], 0)]
    rows += [(4, f"{k} 문서 수", n, docs.loc[k, "문서"], 0) for k, n in (("토론", 38728), ("뉴스", 63572), ("리포트", 3489))]
    rows += [(8, "신용융자 ÷ 예탁금 (%)", 35.78, case.lev.iloc[0], 2), (8, "VIX 변화", -1.05, case.vix_ch.iloc[0], 2)]
    rows += [(12, "DB금융투자 뉴스 논조", 0.591, case.loc[16610, "news_tone"], 3),
             (13, "송원산업 토론 논조", -0.161, case.loc[4430, "board_tone"], 3),
             (13, "송원산업 의견 성분", -0.351, case.loc[4430, "voice"], 3)]
    for page, name, before, after in [(15, "뉴스 · 리포트 논조", 0.25, 0.40), (15, "개인 순매수 · 일 RSI", -0.41, -0.47),
                                      (15, "토론 · 뉴스 논조", -0.03, 0.06), (14, "일 RSI · 주 RSI", 0.71, None),
                                      (14, "외국인 · 개인 순매수", -0.63, None)]:
        rows.append((page, f"{name} 상관 (2020~2021)", before, pair[name, "2020-2021"], 2))
        if after is not None:
            rows.append((page, f"{name} 상관 (2022~2025)", after, pair[name, "2022-2025"], 2))
    rows += [(17, "선택된 규칙이 '의견 중심'", 1, int(rules[rules.selected].weight.iloc[0] == "의견 중심"), 0),
             (17, "송원산업 공포 점수", 81.6, case.loc[4430, "score_f"], 1),
             (17, "DB금융투자 환희 점수", 82.3, case.loc[16610, "score_j"], 1),
             (19, "중기 수익률 × 하락 강도 계수", -2.124, beta["trend_pullback"], 3),
             (19, "시가총액 계수", -1.074, beta["capital"], 3),
             (21, "송원산업 한 달 수익률 (%)", 18.95, ret.loc[4430, "ret"], 2),
             (21, "DB금융투자 한 달 수익률 (%)", -9.60, ret.loc[16610, "ret"], 2),
             (21, "같은 기간 코스피 (%)", -0.92, ret.loc[4430, "kospi"], 2)]
    for side, n, mean, median, wins in (("공포", 74, 4.34, 3.45, 47), ("환희", 18, 2.49, -0.75, 7)):
        r = h.loc[(21, side)]
        rows += [(22, f"{side} 매수 건수", n, r.n, 0), (22, f"{side} 매수 평균 (%)", mean, r["mean"], 2),
                 (22, f"{side} 매수 중앙값 (%)", median, r["median"], 2), (22, f"{side} 매수 이익 건수", wins, r.wins, 0)]
    rows += [(23, "고점 점수가 더 높은 기업·연도", 18, int((hl["고점"] > hl["저점"]).sum()), 0),
             (23, "삼성전자 2025년 저점 점수", 22.1, hl.loc[("삼성전자", 2025), "저점"], 1),
             (23, "삼성전자 2025년 고점 점수", 83.6, hl.loc[("삼성전자", 2025), "고점"], 1)]
    rows += [(24, "수익률 차이 (%p)", 1.85, ci["gap_ret"], 2), (24, "수익률 차이 95% 하한", -5.58, ci["lo_ret"], 2),
             (24, "수익률 차이 95% 상한", 11.75, ci["hi_ret"], 2), (24, "이익 비율 차이 (%p)", 24.6, ci["gap_win"], 1),
             (24, "이익 비율 차이 95% 하한", -15.18, ci["lo_win"], 2), (24, "이익 비율 차이 95% 상한", 58.44, ci["hi_win"], 2)]
    for days, name, fear, joy in ((5, "1주", 0.36, 0.38), (42, "2개월", 6.15, -0.72)):
        rows += [(25, f"{name} 공포 평균 (%)", fear, h.loc[(days, "공포"), "mean"], 2),
                 (25, f"{name} 환희 평균 (%)", joy, h.loc[(days, "환희"), "mean"], 2)]
    rows += [(27, "공포 추가 매수 우위 건수", 48, hold.loc["공포", "better"], 0),
             (27, "공포 평가액 차이 중앙값", 3.60, hold.loc["공포", "median"], 2),
             (27, "환희 전량 매도 우위 건수", 10, hold.loc["환희", "better"], 0),
             (27, "환희 평가액 차이 중앙값", 0.60, hold.loc["환희", "median"], 2)]
    return pd.DataFrame(rows, columns=["발표자료 쪽", "항목", "발표자료", "재계산", "자리"])


def run():
    t = expected()
    # 발표자료에 적은 소수 자리까지 반올림해서 비교한다
    t["일치"] = [abs(a - round(float(b), int(d))) < 10 ** -d / 2 for a, b, d in zip(t["발표자료"], t["재계산"], t["자리"])]
    t["재계산"] = [round(float(b), int(d)) for b, d in zip(t["재계산"], t["자리"])]
    t = t.sort_values("발표자료 쪽", kind="stable").drop(columns="자리")
    t.to_csv(TABLES / "00_check_with_slides.csv", index=False, encoding="utf-8-sig")
    print(f"\n[대조] 발표자료 수치 {len(t)}개 중 {t['일치'].sum()}개 일치")
    if not t["일치"].all():
        print(t[~t["일치"]].to_string(index=False))
    return bool(t["일치"].all())
