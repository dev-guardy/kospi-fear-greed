"""시세, 투자자별 매매, 검색량, 재무제표, 공공 통계 수집"""
import ast
import hashlib
import io
import os
import time
import zipfile

import pandas as pd
import requests

from src.config import LARGE3, RAW

from .common import get, in_parallel, ready, save, use_provided

# marcap: 한국거래소 전 종목의 일별 시세와 시가총액을 연도별 파일로 모은 공개 자료.
# 원 저장소(FinanceData/marcap)는 2026년 12월 현재 열리지 않아, 분석에 쓴 것과 같은 커밋을 가진 포크에서 받는다.
# 파일이 바뀌지 않았는지는 git blob 해시로 확인한다.
MARCAP = "https://raw.githubusercontent.com/{}/marcap/92ef9c0cca22afbf65039baa41c938ce8652b22f/data/marcap-{}.parquet"
MARCAP_FORKS = ["FinanceData", "jongjong-ee", "hanjae9677-hub", "schiva", "ssilb4"]
MARCAP_HASH = {2019: "2b211ad6a42793322697da6424a1419e9674a4a0", 2020: "8b348dcf56c7bd3da350ce6fbe97beec5934b812",
               2021: "f7e4d8eb9df21089c7a6da437722795af6d8e3a6", 2022: "60ee136c6309671fb112b32ff190f7b774c3fad8",
               2023: "ecc188b0bad196701da3a0defded60c13b50ff43", 2024: "b69c5222d015c81f19f90f581faabe4dd1a919b4",
               2025: "e817f0729b787fe03904982a37b1d84d26d70206"}
SISE = "https://api.finance.naver.com/siseJson.naver"
TREND = "https://m.stock.naver.com/api/stock/{}/trend"
DATALAB = "https://naverapihub.apigw.ntruss.com/search-trend/v1/search"
ECOS = "https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/{size}/{table}/{cycle}/{start}/{end}/{item}"
DART = "https://opendart.fss.or.kr/api/"
VIX = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
ECB = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"


# 2019~2025년 자료를 빠짐없이 받았을 때의 행 수
ROWS = {"kospi_index.csv": 1719, "cboe_vix.csv": 1599, "ecb_fx.csv": 1602, "bok_bond_yield.csv": 1542,
        "bok_margin_deposit.csv": 84, "naver_price_sample.parquet": 139864, "investor_flow.parquet": 129336}


# 1. 시세 --------------------------------------------------------------------------------------
def marcap_file(year):
    """포크를 차례로 돌며 해시가 맞는 파일을 찾는다"""
    for owner in MARCAP_FORKS:
        try:
            body = get(MARCAP.format(owner, year), tries=2).content
        except requests.RequestException:
            continue
        if hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest() == MARCAP_HASH[year]:
            return body
    raise SystemExit(f"{year}년 시세 파일을 받지 못했습니다. 제출한 분석데이터의 kospi_daily 폴더를 data/raw에 넣어 주세요.")


def daily_prices(year):
    """당시 코스피에 상장돼 있던 전 종목의 일봉. 이후 상장폐지된 종목도 들어 있다."""
    d = pd.read_parquet(io.BytesIO(marcap_file(year))).reset_index()
    d = d[d.Market == "KOSPI"].sort_values(["Code", "Date"])
    d.columns = d.columns.str.lower()
    return d[["date", "code", "name", "open", "high", "low", "close", "volume", "changes", "stocks", "marcap"]]


def naver_daily(symbol, start, end):
    """네이버 일봉. 종목은 액면분할 등이 반영된 수정주가, KOSPI는 지수"""
    r = get(SISE, {"symbol": symbol, "requestType": 1, "startTime": start, "endTime": end, "timeframe": "day"})
    # 응답이 작은따옴표를 쓴 목록이라 json으로는 읽히지 않는다
    rows = ast.literal_eval(r.content.decode().strip())
    d = pd.DataFrame([v[:6] for v in rows[1:]], columns=["date", "open", "high", "low", "close", "volume"])
    d["date"] = pd.to_datetime(d.date)
    return d


# 2. 투자자별 순매수 -----------------------------------------------------------------------------
def investor_flow(code, start="20201030", end="20260101"):
    """개인, 외국인, 기관의 일별 순매수 수량. 기준일 이전 50행씩 과거로 넘어간다."""
    fields = {"volume": "accumulatedTradingVolume", "retail": "individualPureBuyQuant",
              "foreign": "foreignerPureBuyQuant", "institution": "organPureBuyQuant"}
    parts = []
    while end > start:
        rows = get(TREND.format(code), {"bizdate": end, "pageSize": 50}).json()
        parts += [[r["bizdate"], *(r[k] for k in fields.values())] for r in rows]
        if len(rows) < 50:
            break
        end = min(r["bizdate"] for r in rows)
    d = pd.DataFrame(parts, columns=["date", *fields])
    for c in fields:
        d[c] = pd.to_numeric(d[c].astype(str).str.replace(",", ""), errors="coerce")
    d["date"] = pd.to_datetime(d.date)
    return d[d.date >= start].assign(code=code).sort_values("date")


# 3. 공공 통계 -----------------------------------------------------------------------------------
def ecos(table, cycle, item, periods):
    """한국은행 통계. 인증키가 없으면 한 번에 10행만 주는 공개 예제 키(sample)로 나눠 받는다."""
    key = os.environ.get("ECOS_API_KEY") or "sample"

    def one(period):
        url = ECOS.format(key=key, size=10, table=table, cycle=cycle, start=period[0], end=period[1], item=item)
        for wait in (2, 5, 15, 30, 0):
            found = get(url).json().get("StatisticSearch", {"list_total_count": 0, "row": []})
            # 두 주(여덟 달) 동안 통계가 하나도 없을 수는 없다. 요청이 몰리면 빈 응답이 정상 코드로 오므로 다시 받는다.
            if found["row"] and len(found["row"]) == found["list_total_count"]:
                return found["row"]
            time.sleep(wait)
        raise SystemExit(f"한국은행 통계 {item}의 {period[0]}~{period[1]} 구간을 받지 못했습니다. 잠시 뒤 다시 실행해 주세요.")

    rows = [r for part in in_parallel(one, periods, f"한국은행 {item}") for r in part]
    return pd.Series({r["TIME"]: float(r["DATA_VALUE"]) for r in rows}).sort_index()


def bond_yields(start="2019-10-01", end="2025-12-31"):
    """국고채 3년, 회사채 3년(AA-) 금리. 두 금리의 차이가 신용스프레드"""
    end = pd.Timestamp(end)
    days = pd.date_range(start, end, freq="14D")
    periods = [(f"{d:%Y%m%d}", f"{min(d + pd.Timedelta(days=13), end):%Y%m%d}") for d in days]
    d = pd.DataFrame({name: ecos("817Y002", "D", item, periods)
                      for name, item in (("treasury3", "010200000"), ("corporate3", "010300000"))})
    d.index = pd.to_datetime(d.index)
    return d.rename_axis("date").reset_index()


def margin_deposit(start="2019-01", end="2025-12"):
    """투자자 예탁금, 신용융자 잔고, 위탁매매 미수금 (월말)"""
    months = pd.period_range(start, end, freq="M")
    periods = [(m.strftime("%Y%m"), min(m + 7, months[-1]).strftime("%Y%m")) for m in months[::8]]
    d = pd.DataFrame({name: ecos("901Y056", "M", item, periods)
                      for name, item in (("deposit", "S23A"), ("margin", "S23E"), ("unsettled", "S23D"))})
    d.index = d.index.str[:4] + "-" + d.index.str[4:]
    return d.rename_axis("month").reset_index()


def exchange_rate():
    """유럽중앙은행의 1유로당 달러와 원. 원/달러 환율은 두 값을 나눠 구한다"""
    with zipfile.ZipFile(io.BytesIO(get(ECB).content)) as z:
        d = pd.read_csv(z.open(z.namelist()[0]), usecols=["Date", "USD", "KRW"], parse_dates=["Date"])
    d = d.rename(columns={"Date": "date"}).dropna().sort_values("date")
    return d[d.date.between("2019-10-01", "2025-12-31")]


def vix():
    """시카고옵션거래소 VIX 종가"""
    d = pd.read_csv(io.BytesIO(get(VIX).content), parse_dates=["DATE"])
    d = d[["DATE", "CLOSE"]].rename(columns={"DATE": "date", "CLOSE": "vix"})
    return d[d.date.between("2019-10-01", "2025-12-31")]


# 4. 인증키가 필요한 자료 --------------------------------------------------------------------------
def dart(endpoint, **params):
    """OpenDART 요청. 오류가 나도 HTTP 상태는 정상이라 본문의 status를 확인한다"""
    body = get(DART + endpoint, {"crtfc_key": os.environ["DART_API_KEY"], **params}).json()
    if body["status"] not in ("000", "013"):        # 013: 조회된 자료 없음
        raise RuntimeError("OpenDART: " + body["message"])
    return body


def sample_companies(size=100):
    """표본 100종목 추출

    2020년 3분기 보고서를 낸 유가증권시장 기업 명부를 종목코드의 해시값 순서로 정렬해 앞의 100개를 뽑는다.
    주가나 문서 수를 보기 전에 정한 순서라 사람이 고른 영향이 들어가지 않는다.
    """
    rows, page = [], 1
    while True:
        body = dart("list.json", bgn_de="20201001", end_de="20201231", corp_cls="Y", pblntf_detail_ty="A003",
                    page_count=100, page_no=page, last_reprt_at="N")
        rows += body["list"]
        if page >= int(body["total_page"]):
            break
        page += 1
    d = pd.DataFrame(rows)
    d = d[d.report_nm.str.fullmatch(r"분기보고서\s*\(2020\.09\)") & d.stock_code.str.fullmatch(r"\d{6}")]
    d = d.sort_values("rcept_dt").drop_duplicates("stock_code")
    d["draw"] = [hashlib.sha256(f"8group-kospi-fear-greed-v1/{c}".encode()).hexdigest() for c in d.stock_code]
    d = d.sort_values("draw").head(size).rename(columns={"stock_code": "code", "corp_name": "name"})
    d["sample_order"] = range(len(d))
    return d[["code", "name", "corp_code", "rcept_no", "rcept_dt", "sample_order"]]


def financials(corp_codes):
    """분기별 매출액, 영업이익, 자산, 부채. 접수번호 앞 8자리가 공시일이라 그 뒤의 주에만 붙일 수 있다."""
    reports = {1: "11013", 2: "11012", 3: "11014", 4: "11011"}
    names = {"매출액": "sales", "영업이익": "op_income", "자산총계": "assets", "부채총계": "debt"}
    codes = [f"{int(c):08d}" for c in corp_codes]
    jobs = [(y, q, codes[i:i + 50]) for y in range(2020, 2026) for q in reports for i in range(0, len(codes), 50)
            if (2020, 1) <= (y, q) <= (2025, 3)]

    def one(job):
        year, quarter, batch = job
        body = dart("fnlttMultiAcnt.json", corp_code=",".join(batch), bsns_year=year, reprt_code=reports[quarter])
        return pd.DataFrame(body.get("list", [])).assign(period=year * 10 + quarter)

    d = pd.concat(in_parallel(one, jobs, "OpenDART", workers=3), ignore_index=True)
    d = d[(d.currency == "KRW") & d.account_nm.isin(names)].copy()
    # 분기·반기 보고서의 손익은 누적 금액, 사업보고서는 연간 금액을 쓴다
    running = d.account_nm.isin(["매출액", "영업이익"]) & (d.reprt_code != "11011")
    amount = d.thstrm_amount.where(~running, d.thstrm_add_amount).astype("string").str.replace(",", "")
    d["value"] = pd.to_numeric(amount, errors="coerce")
    g = d.groupby(["stock_code", "rcept_no", "period", "fs_div", "account_nm"]).value.agg(["first", "nunique"])
    # 한 보고서에 같은 계정이 서로 다른 금액으로 두 번 나오면 쓰지 않는다
    d = g["first"].where(g["nunique"] == 1).unstack().rename(columns=names).reset_index()
    d = d.rename(columns={"stock_code": "code"})
    d["received"] = pd.to_datetime(d.rcept_no.str[:8])
    # 같은 날 여러 보고서가 있으면 최근 분기와 연결재무제표를 쓰고, 나중에 낸 과거 분기 정정은 제외한다
    d = d[d.assets > 0].sort_values(["code", "received", "period", "fs_div"], ascending=[True, True, False, True])
    d = d.drop_duplicates(["code", "received"])
    return d[d.period == d.groupby("code").period.cummax()]


def search_index(name, start="2020-09-01", end="2025-12-31"):
    """네이버 데이터랩 일별 검색 상대량 (조회 기간 최댓값 = 100)"""
    head = {"X-NCP-APIGW-API-KEY-ID": os.environ["NAVER_CLIENT_ID"],
            "X-NCP-APIGW-API-KEY": os.environ["NAVER_CLIENT_SECRET"]}
    body = {"startDate": start, "endDate": end, "timeUnit": "date",
            "keywordGroups": [{"groupName": name, "keywords": [name]}]}
    r = requests.post(DATALAB, headers=head, json=body, timeout=30)
    r.raise_for_status()
    d = pd.DataFrame(r.json()["results"][0]["data"], columns=["period", "ratio"])      # 검색량이 적은 이름은 빈 표
    d = d.rename(columns={"period": "date", "ratio": "search_index"})
    return d.assign(date=pd.to_datetime(d.date))


def check_files():
    """중간에 빠진 응답이 없는지 행 수와 결측으로 확인"""
    for name, expected in ROWS.items():
        d = pd.read_csv(RAW / name) if name.endswith("csv") else pd.read_parquet(RAW / name)
        gaps = int(d.drop(columns="volume", errors="ignore").isna().any(axis=1).sum())   # 거래량은 원자료에도 빈 날이 있다
        if len(d) != expected or gaps:
            print(f"  [확인 필요] {name}: {len(d):,}행(예상 {expected:,}행), 결측 {gaps}행. "
                  f"data/raw/{name}을 지우고 다시 실행하면 새로 받습니다.")


def collect(fresh=False):
    """시장 자료 전체. fresh=True이면 인증키가 필요한 자료도 API로 새로 받는다."""
    print("[수집 1/3] 시세와 공공 통계")
    for year in range(2019, 2026):
        if not ready(f"kospi_daily/kospi_{year}.parquet"):
            save(daily_prices(year), f"kospi_daily/kospi_{year}.parquet")
    for name, f in {"kospi_index.csv": lambda: naver_daily("KOSPI", "20190101", "20251231"), "cboe_vix.csv": vix,
                    "ecb_fx.csv": exchange_rate, "bok_bond_yield.csv": bond_yields,
                    "bok_margin_deposit.csv": margin_deposit}.items():
        if not ready(name):
            save(f(), name)

    print("[수집 2/3] 표본 종목의 수정주가, 투자자별 순매수, 검색량, 재무제표")
    if not ready("sample100.csv"):
        save(sample_companies(), "sample100.csv") if fresh else use_provided("sample100.csv", "sample100.csv")
    from .documents import sample100
    sample = sample100()
    codes = [*sample.code, *(c for c in LARGE3 if c not in set(sample.code))]
    if not ready("naver_price_sample.parquet"):
        parts = in_parallel(lambda c: naver_daily(c, "20200601", "20251231").assign(code=c), codes, "수정주가")
        save(pd.concat(parts, ignore_index=True), "naver_price_sample.parquet")
    if not ready("investor_flow.parquet"):
        save(pd.concat(in_parallel(investor_flow, codes, "투자자별 순매수"), ignore_index=True), "investor_flow.parquet")
    if not ready("search_index.parquet"):
        if fresh:
            names = {**dict(zip(sample.code, sample.name)), **LARGE3}
            parts = in_parallel(lambda c: search_index(names[c]).assign(code=c), codes, "검색량", workers=2)
            save(pd.concat([p for p in parts if len(p)], ignore_index=True), "search_index.parquet")
        else:
            use_provided("search_index.parquet", "search_index.parquet")
    if not ready("dart_financials.parquet"):
        if fresh:
            save(financials(sample.corp_code), "dart_financials.parquet")
        else:
            use_provided("dart_financials.parquet", "dart_financials.parquet")
    check_files()
