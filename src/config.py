"""경로, 분석 기간, 공통 상수"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"              # 수집 코드가 만드는 원자료
PROVIDED = ROOT / "data" / "provided"    # API 키가 있어야 얻을 수 있는 결과 (저장소에 포함)
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

START = pd.Timestamp("2020-01-01")   # 지수 산출 시작
TEST = pd.Timestamp("2022-01-01")    # 이 날짜 전까지가 기준기간, 이후가 검증기간
END = pd.Timestamp("2025-12-31")     # 분석 종료일

KEY = ["code", "date"]               # 분석 단위: 종목코드 x 주 마지막 거래일
TONES = ["negative", "neutral", "positive"]
PARTS = ["voice", "behavior", "price", "market"]   # 의견, 거래 행동, 가격, 시장 환경
SIDES = ["공포", "환희"]

FEE = 0.0015                         # 매수, 매도 각각의 거래비용
MONTH = 21                           # 한 달 = 21거래일
LARGE3 = {"005930": "삼성전자", "000660": "SK하이닉스", "005380": "현대차"}

for folder in (RAW, PROCESSED, TABLES, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)
