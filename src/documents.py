"""문서 점수: LLM 판독 결과를 0~100점 세 개(부정/중립/긍정)로 맞추고 주간으로 집계"""
import hashlib

import numpy as np
import pandas as pd

from .config import RAW, TEST, TONES

NEWS_LABELS = ["bad", "neutral", "mixed", "good"]


def is_holdout(doc_id):
    """문서 ID 해시로 약 20%를 떼어 지수에는 넣지 않고 판독 점검용으로 남긴다"""
    digest = hashlib.sha256(f"sem-eval-2020/{doc_id}".encode()).hexdigest()
    return int(digest[:8], 16) % 5 == 0


def label_to_score(docs):
    """범주별 평균 점수표

    LLM이 세 점수를 직접 매긴 문서와 범주(good, bad, F, J ...)만 받은 문서가 섞여 있다.
    두 가지가 모두 있는 2020~2021년 문서에서 범주별 평균 점수를 구해 환산표로 쓴다.
    표본이 적은 범주는 같은 출처 평균 4건(리포트는 같은 범주 뉴스 20건) 쪽으로 당겨 준다.
    """
    score = ["llm_" + t for t in TONES]
    base = docs[(docs.date < TEST) & ~docs.held & docs.label.notna() & docs.llm_positive.notna()]
    rows = []
    for kind, g in base.groupby("kind"):
        if kind == "리포트":   # 건수가 적어 아래에서 뉴스 환산표를 빌려 계산
            continue
        prior = g[score].mean()
        for label, x in g.groupby("label"):
            rows.append([kind, label, len(x), *((x[score].sum() + 4 * prior) / (len(x) + 4))])
    table = pd.DataFrame(rows, columns=["kind", "label", "n", *TONES]).set_index(["kind", "label"])
    for label in NEWS_LABELS:
        x = base[(base.kind == "리포트") & (base.label == label)]
        prior = table.loc[("뉴스", label), TONES].to_numpy(float)
        table.loc[("리포트", label), :] = [len(x), *((x[score].sum().to_numpy() + 20 * prior) / (len(x) + 20))]
    return table


def load_documents():
    docs = pd.read_parquet(RAW / "documents.parquet")
    docs["held"] = docs.id.map(is_holdout)
    table = label_to_score(docs)
    mapped = docs[["kind", "label"]].merge(table[TONES].reset_index(), on=["kind", "label"], how="left")
    # 직접 매긴 점수가 있으면 그대로 쓰고, 범주만 있는 문서에는 환산표의 점수를 넣는다
    direct = docs.llm_positive.notna()
    docs["method"] = np.where(direct, "직접 점수", "범주 환산")
    for t in TONES:
        docs[t] = docs["llm_" + t].where(direct, mapped[t].to_numpy())
    assert np.allclose(docs[TONES].sum(axis=1), 100)
    return docs, table


def window_sums(panel, docs, prefix):
    """종목별로 최근 7일/30일에 나온 문서 수, 작성일 수, 세 점수의 합

    released는 작성일(발행일), date는 그 문서를 쓸 수 있는 첫 주 마감일이다. 둘 다 기준일 이전이어야 한다.
    """
    names = [f"{prefix}_{h}_{v}" for h in (7, 30) for v in ("n", "days", *TONES)]
    out = np.zeros((len(panel), len(names)))
    position = panel.groupby("code", sort=False).indices
    for code, g in docs.groupby("code"):
        if code not in position:
            continue
        rows = position[code]
        now = panel.date.to_numpy("datetime64[D]")[rows][:, None]
        g = g.sort_values("released")
        day = g.released.to_numpy("datetime64[D]")
        ready = g.date.to_numpy("datetime64[D]")
        # 작성일이 바뀌는 자리. 글이 며칠에 걸쳐 나왔는지 셀 때 쓴다
        first_of_day = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
        score = g[TONES].to_numpy() / 100
        for j, h in enumerate((7, 30)):
            # 행이 기준 주, 열이 문서인 표. 기간 안에 있으면 True
            use = (day <= now) & (ready <= now) & (day > now - np.timedelta64(h, "D"))
            out[rows, j * 5] = use.sum(axis=1)
            out[rows, j * 5 + 1] = np.logical_or.reduceat(use, first_of_day, axis=1).sum(axis=1)
            out[rows, j * 5 + 2:(j + 1) * 5] = np.einsum("ij,jk->ik", use.astype(float), score)
    return pd.DataFrame(out, columns=names, index=panel.index)
