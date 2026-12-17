"""전체 실행: 수집 -> LLM 판독 연결 -> 분석 -> 발표자료 수치 대조

    python main.py                      # 전체 (문서는 보고서 사례가 있는 1주만 수집)
    python main.py --docs 2022-06       # 원하는 달의 문서 수집
    python main.py --docs all           # 2020~2025년 문서까지 모두 수집
    python main.py analyze check        # 이미 모은 자료로 분석과 대조만
    python main.py read --retest 96     # LLM에 같은 문서를 다시 물어 일치율 확인 (OPENROUTER_API_KEY 필요)

옵션과 API 키 설명은 README.md 참고.
"""
import argparse
import os
import re
import time

import pandas as pd
from dotenv import load_dotenv

from src.config import RAW, ROOT, TABLES

STEPS = ["collect", "read", "analyze", "check"]
# week는 송원산업과 DB금융투자 사례(2024-09-13)가 들어 있는 주
DOCS = {"none": (), "week": ("2024-09-07", "2024-09-13"), "all": ("2020-01-01", "2025-12-31")}


def need_keys(names):
    """한참 수집한 뒤에 멈추지 않도록 필요한 키가 있는지 먼저 본다"""
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise SystemExit(f".env에 {', '.join(missing)} 값을 넣어야 합니다. README의 'API 키' 절을 참고해 주세요.")


def docs_range(value):
    """--docs 값: none, week, all 또는 연월(2022-06)"""
    if value in DOCS:
        return DOCS[value]
    if re.fullmatch(r"202[0-5]-(0[1-9]|1[0-2])", value):
        month = pd.Period(value)
        return str(month.start_time.date()), str(month.end_time.date())
    raise argparse.ArgumentTypeError("none, week, all 또는 2020-01~2025-12 사이의 연월로 적어 주세요")


def main():
    parser = argparse.ArgumentParser(description="코스피 공포·환희 지수 분석")
    parser.add_argument("steps", nargs="*", metavar="단계", help="collect read analyze check 중 골라 쓰기 (생략하면 전부)")
    parser.add_argument("--docs", type=docs_range, default="week", metavar="범위",
                        help="문서 수집 범위: week(1주, 기본), 연월(예: 2022-06), all(6년), none")
    parser.add_argument("--fresh", action="store_true", help="검색량, 재무제표, 표본 명부도 API로 새로 수집")
    parser.add_argument("--new", type=int, default=0, metavar="N", help="아직 판독하지 않은 문서 N건을 LLM으로 판독")
    parser.add_argument("--retest", type=int, default=0, metavar="N", help="출처별 N건을 LLM에 다시 물어 비교")
    args = parser.parse_args()
    steps = args.steps or STEPS
    if set(steps) - set(STEPS):
        parser.error(f"단계는 {', '.join(STEPS)} 중에서 골라 주세요")

    load_dotenv(ROOT / ".env")   # .env가 없어도 그대로 진행된다
    began = time.time()
    if "collect" in steps:
        from collect import documents, market
        if args.fresh:
            need_keys(["DART_API_KEY", "NAVER_CLIENT_ID", "NAVER_CLIENT_SECRET"])
        market.collect(fresh=args.fresh)
        documents.collect(*args.docs)
    if "read" in steps:
        from collect import llm_scoring
        # --new나 --retest를 줄 때만 API를 부른다. 기본 실행은 저장된 판독 결과를 쓴다
        if args.new or args.retest:
            need_keys(["OPENROUTER_API_KEY"])
        llm_scoring.run(new=args.new)
        if args.retest:
            table = llm_scoring.retest(args.retest)
            table.to_csv(TABLES / "28_llm_retest.csv", index=False, encoding="utf-8-sig")
            print(table.round(2).to_string(index=False))
    if "analyze" in steps:
        if not (RAW / "documents.parquet").exists():
            raise SystemExit("data/raw가 비어 있습니다. 먼저 python main.py collect read를 실행해 주세요.")
        from src import analysis
        analysis.run()
    if "check" in steps:
        from src import check
        check.run()
    print(f"\n전체 소요 시간 {(time.time() - began) / 60:.1f}분")


if __name__ == "__main__":
    main()
