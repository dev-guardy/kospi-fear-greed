"""기사 제목, 종목토론 글, 증권사 리포트 수집

세 출처 모두 '종목코드 x 그 주의 마지막 거래일(date)'을 붙여 data/raw/documents_text.parquet에 모은다.
글쓴이, 조회수 같은 개인 관련 항목은 저장하지 않는다.
"""
import hashlib
import re
import unicodedata
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from src.config import LARGE3, RAW

from .common import Blocked, get, in_parallel, keep_part, monthly, plain, ready, save

NAVER = "https://stock.naver.com/api"
SITEMAP = "https://www.hankyung.com/sitemap/{:%Y/%m/%d}"
# 차례로 광고 글, 연락처, 증권 기사에 나오는 단어, 기업명 뒤에 붙는 조사
AD = r"리딩방|오픈채팅|오픈카톡|무료.?체험.{0,6}(?:방|종목)|수익.{0,5}보장|카톡.{0,4}문의|프로필.{0,4}링크"
CONTACT = r"https?://\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|01[016789][- ]?\d{3,4}[- ]?\d{4}"
MONEY = re.compile(r"투자|주[가식주]|주당|증[시권자]|시총|공시|종목|코스닥|상장|매[수도출]|영업|실적|대표이사|공급계약|배당|"
                   r"특징주|순익|주도주|급등|급락|상한가|거래량|거래소")
PARTICLE = r"(?=$|[^0-9A-Z가-힣]|(?:으로|에서|에게|까지|부터|와|과|의|에|가|은|는|이|도|를|을)(?:$|[^0-9A-Z가-힣]))"


def sample100():
    return pd.read_csv(RAW / "sample100.csv", dtype={"code": str}).sort_values("sample_order")


def trading_weeks():
    """주(토~금)마다 첫 거래일과 마지막 거래일"""
    days = pd.read_csv(RAW / "kospi_index.csv", parse_dates=["date"]).date
    g = days.groupby(days.dt.to_period("W-FRI"))
    return pd.DataFrame({"first": g.min(), "last": g.max()})


def week_end(days, weeks):
    """날짜가 속한 주의 마지막 거래일. 휴장으로 이미 지난 주라면 다음 주로 넘긴다."""
    ends = weeks["last"].to_numpy()
    i = np.searchsorted(ends, pd.DatetimeIndex(days).to_numpy())
    return pd.to_datetime(np.where(i < len(ends), ends[np.minimum(i, len(ends) - 1)], np.datetime64("NaT")))


def rotation(weeks):
    """토론 글을 모은 종목·주: 표본 100종목을 매주 20종목씩, 5주에 한 바퀴"""
    codes = sample100().code.to_numpy()
    days = weeks["last"][weeks["last"] >= "2021-01-01"]
    return pd.DataFrame([(d, codes[(i * 20 + j) % 100]) for i, d in enumerate(days) for j in range(20)],
                        columns=["date", "code"])


def clean(text):
    """링크, 메일, 전화번호를 지우고 275자까지 남긴다"""
    return " ".join(re.sub(CONTACT, " ", text).split())[:275]


# 1. 한국경제 사이트맵의 기사 제목 ----------------------------------------------------------------
def news_titles(day):
    """하루치 사이트맵에서 기사 번호와 제목을 뽑는다"""
    page = get(SITEMAP.format(day)).content.decode()
    links = re.findall(r'<h1\b[^>]*class="news_tit"[^>]*>\s*<a\b[^>]*href="([^"]+)"[^>]*>(.*?)</a>', page, re.S)
    rows = {}
    for href, title in links:
        if "/article/" in href:
            rows.setdefault(urlsplit(href).path.rstrip("/").split("/")[-1], plain(title))
    return pd.DataFrame({"id": list(rows), "released": day, "text": list(rows.values())}, dtype=object)


def squeeze(text):
    """띄어쓰기, 전각·반각, 대소문자 차이를 없앤다"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).upper()


class CompanyFinder:
    """기사 제목에서 기업명을 찾는다

    - 왼쪽부터 읽으면서 가장 긴 이름을 먼저 맞춘다. 'SK하이닉스'가 'SK'로 잡히지 않는다.
    - 두 글자 이하 이름과 네 글자 이하 영문 이름은 일반 단어와 겹치기 쉬워서, 앞뒤가 끊겨 있고
      제목에 증권 관련 단어가 있을 때만 인정한다.
    """

    def __init__(self, names):
        self.by_head = {}
        self.short = {}
        for name in names:
            key = squeeze(name)
            self.by_head.setdefault(key[:2], {})[key] = name
            if len(key) <= 2 or (len(key) <= 4 and key.isascii()):
                self.short[key] = re.compile(r"(?<![0-9A-Z가-힣])" + re.escape(key) + PARTICLE)
        self.by_head = {h: sorted(d.items(), key=lambda kv: -len(kv[0])) for h, d in self.by_head.items()}

    def find(self, title):
        spaced = unicodedata.normalize("NFKC", title).upper()
        text = "".join(spaced.split())
        found, i = set(), 0
        while i < len(text):
            for key, name in self.by_head.get(text[i:i + 2], ()):
                if text.startswith(key, i):
                    if key not in self.short or (self.short[key].search(spaced) and MONEY.search(spaced)):
                        found.add(name)
                    i += len(key)
                    break
            else:
                i += 1
        return found


def company_names(weeks, start, end):
    """주별 기업명 -> 종목코드. 사명이 바뀐 기업은 당시 이름으로 연결된다."""
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    d = pd.concat(pd.read_parquet(RAW / f"kospi_daily/kospi_{y}.parquet", columns=["date", "code", "name"]) for y in years)
    d["date"] = week_end(d.date, weeks)
    d = d.drop_duplicates()
    s = sample100()[["code", "name"]]                        # 공시 명부의 기업명도 함께 찾는다
    return pd.concat([d, d[["date", "code"]].drop_duplicates().merge(s, on="code")]).drop_duplicates()


def collect_news(start, end, weeks):
    """기사 제목을 받아 그 주의 기업명과 맞춰 보고 종목코드를 붙인다"""
    parts = [keep_part("기사제목", a, b, lambda: pd.concat(in_parallel(news_titles, pd.date_range(a, b), "사이트맵")))
             for a, b in monthly(start, end)]
    titles = pd.concat(parts, ignore_index=True)
    titles["released"] = pd.to_datetime(titles.released)
    names = company_names(weeks, start, end)
    finder = CompanyFinder(names.name.unique())
    titles["name"] = [sorted(finder.find(t)) for t in titles.text]
    titles["date"] = week_end(titles.released, weeks)
    # 제목 하나에 기업이 둘 나오면 두 행으로 나눈다
    linked = titles.explode("name").dropna(subset=["name", "date"]).merge(names, on=["date", "name"])
    linked["norm"] = linked.text.map(squeeze)
    # 같은 제목이 한 주에 여러 번 올라오면 먼저 나온 것만 남긴다
    linked = linked.sort_values(["released", "id"]).drop_duplicates(["code", "date", "norm"]).drop_duplicates(["code", "id"])
    print(f"  뉴스: 제목 {len(titles):,}건, 기업이 연결된 기사 {linked.id.nunique():,}건, 기사·종목 {len(linked):,}쌍")
    return linked[["code", "date", "id", "released", "text"]].assign(kind="뉴스")


# 2. 네이버 종목토론 ------------------------------------------------------------------------------
def board_page(code, offset, size=40):
    return get(NAVER + "/community/discussion/posts/by-item",
               {"itemCode": code, "discussionType": "domesticStock", "pageSize": size, "isHolderOnly": "false",
                "excludesItemNews": "true", "isItemNewsOnly": "false", "offset": offset}).json()


def offset_after(moment):
    """글 번호는 시간순으로 커진다. 삼성전자 토론방에서 이분 탐색으로 해당 시각 뒤의 첫 글 번호를 찾는다."""
    low, high = 145_000_000, 432_500_000
    while low < high:
        mid = (low + high) // 2
        first = board_page("005930", -mid, 1)["posts"]
        if first and pd.Timestamp(first[0]["writtenAt"]) <= moment:
            low = mid + 1
        else:
            high = mid
    return -low


def read_posts(code, start, end, offset, limit):
    """start~end 사이의 일반 글을 최신 글부터 limit건까지 읽고 광고, 중복, 짧은 글을 뺀다"""
    posts = {}
    while len(posts) < limit:
        page = board_page(code, offset)
        for p in page["posts"]:
            written = pd.Timestamp(p["writtenAt"])
            if start <= written <= end and p["postType"] == "normal":
                text = clean(plain(p.get("title")) + " " + plain(p.get("contentSwReplaced")))
                posts[str(p["id"])] = (written.normalize(), text)
        # 다음 쪽이 없거나 찾는 기간보다 오래된 글이 나오면 멈춘다
        following = page.get("lastOffset")
        if not page["posts"] or pd.Timestamp(page["posts"][-1]["writtenAt"]) < start or not following \
                or int(following) == offset:
            break
        offset = int(following)
    d = pd.DataFrame([(code, i, *v) for i, v in posts.items()], columns=["code", "id", "released", "text"])
    # 기호를 뺀 글자로 비교해야 점이나 느낌표만 다른 도배 글이 걸러진다
    norm = d.text.str.replace(r"[^가-힣A-Za-z0-9ㄱ-ㅎㅏ-ㅣ]", "", regex=True).str.lower()
    return d[(norm.str.len() >= 4) & ~norm.duplicated() & ~d.text.str.contains(AD)].copy()


def hash_order(ids, salt):
    """글 번호의 해시값 순서. 조회수나 추천 수와 관계없이 고르고, 다시 실행해도 같은 글이 나온다."""
    return ids.map(lambda i: hashlib.sha256(salt.format(i).encode()).hexdigest())


def pick_by_day(d, salt, keep):
    """작성일별로 한 건씩 돌아가며 해시 순서로 keep건 (하루에 몰린 글이 표본을 채우지 않게 한다)"""
    d = d.assign(order=hash_order(d.id, salt)).sort_values("order")
    d["turn"] = d.groupby("released").cumcount()
    return d.sort_values(["turn", "order"]).head(keep)


def weekly_posts(code, day, offset):
    """순환 표본: 기준일까지 7일 동안의 최신 글 32건에서 8건을 고르고, 남은 글에서 2건을 더한다

    처음 8건은 글이 4건 이상이고 이틀 이상에 걸쳐 있을 때만 뽑는다.
    """
    d = read_posts(code, day - pd.Timedelta(days=6), day + pd.Timedelta("23:59:59"), offset, limit=32)
    enough = len(d) >= 4 and d.released.nunique() >= 2
    if not enough:
        return pick_by_day(d, "kospi-month-2/{}", 2)
    main = pick_by_day(d, "{}kospi-journal-8", 8)
    rest = d[~d.id.isin(main.id)]
    return pd.concat([main, pick_by_day(rest, "kospi-month-2/{}", 2)]) if len(rest) else main


def large_posts(code, close, offset, keep=12):
    """대형 3사: 글이 많아 2024년부터 매주 첫 거래일과 마지막 거래일의 장 마감 전 글에서 keep건씩"""
    d = read_posts(code, close.normalize(), close, offset, limit=45)
    d["order"] = hash_order(d.id, "largecap-2025-v1/{}")
    return d.sort_values("order").head(keep)


def collect_board(start, end, weeks):
    """2021년부터 주마다 정해진 종목의 글을 모은다"""
    plan = rotation(weeks)

    def one_week(week):
        last = week["last"]
        offset = offset_after(last + pd.Timedelta("23:59:59"))
        parts = [weekly_posts(c, last, offset) for c in plan.code[plan.date == last]]
        if last >= pd.Timestamp("2024-01-01"):
            for day in sorted({week["first"], last}):
                close = day + pd.Timedelta("15:30:00")   # 정규장 마감
                offset = offset_after(close)
                parts += [large_posts(c, close, offset) for c in LARGE3]
        return pd.concat([p for p in parts if len(p)])[["code", "id", "released", "text"]].assign(date=last)

    parts = []
    for a, b in monthly(start, end):
        chosen = weeks[weeks["last"].between(max(a, pd.Timestamp("2021-01-01")), b)]
        if len(chosen):
            rows = [r for _, r in chosen.iterrows()]
            parts.append(keep_part("토론", a, b, lambda: pd.concat(in_parallel(one_week, rows, "주"), ignore_index=True)))
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    print(f"  토론: {d.code.nunique()}종목 {len(d):,}건")
    return d.assign(kind="토론")


# 3. 증권사 리포트 ---------------------------------------------------------------------------------
def report_list(month):
    """한 달 동안 나온 기업 리포트의 제목, 요약, 목표주가"""
    rows, index = [], 0
    while True:
        page = get(NAVER + "/stockSecurity/researches/v2/company",
                   {"index": index, "size": 50, "startDate": str(month.start_time.date()),
                    "endDate": str(month.end_time.date())}).json()
        for r in page["items"]:
            rows.append((r["nid"], r["itemCode"], r["writeDate"][:10], r["brokerCode"], r.get("goalPrice"),
                         r.get("opinionType"), clean(f"{plain(r['title'])} {plain(r.get('content'))[:1000]}")))
        if not page["hasNext"]:
            break
        index += 1
    return pd.DataFrame(rows, columns=["id", "code", "released", "broker", "target", "opinion", "text"])


def collect_reports(weeks):
    """표본 종목의 2021~2025년 리포트. 목표주가는 90일 전 값과 비교하므로 문서 수집 기간과 관계없이 모두 받는다."""
    months = pd.period_range("2021-01", "2025-12", freq="M")
    d = pd.concat(in_parallel(report_list, months, "리포트 목록"), ignore_index=True)
    d = d[d.code.isin([*sample100().code, *LARGE3])].drop_duplicates("id")
    d["target"] = pd.to_numeric(d.target.astype(str).str.replace(",", ""), errors="coerce")
    d["released"] = pd.to_datetime(d.released)
    d["date"] = week_end(d.released, weeks)
    print(f"  리포트: {d.code.nunique()}종목 {len(d):,}건")
    return d.assign(kind="리포트")


def collect(start=None, end=None):
    """기간을 주지 않으면 지수 계산에 필요한 리포트 목표주가만 받는다"""
    print("[수집 3/3] 문서", f"({start} ~ {end})" if start else "(목표주가만)")
    weeks = trading_weeks()
    if start or not ready("report_targets.csv"):
        reports = collect_reports(weeks)
        targets = reports[["id", "code", "broker", "released", "target", "opinion"]].rename(columns={"released": "date"})
        save(targets.sort_values(["code", "date", "id"]), "report_targets.csv")
    if not start:
        return
    parts = [reports[reports.released.between(start, end)]]
    for name, work in (("뉴스", collect_news), ("토론", collect_board)):
        try:
            parts.append(work(start, end, weeks))
        except Blocked as site:
            print(f"  {name}: {site}가 요청을 잠시 막아 건너뜁니다. 몇 시간 뒤 다시 실행하면 남은 달부터 이어 받습니다.")
            print("        지수 계산은 저장된 판독 결과(data/provided)를 쓰므로 분석 결과에는 영향이 없습니다.")
    docs = pd.concat(parts, ignore_index=True)
    docs["id"] = docs.id.astype(str)         # 리포트 번호만 정수라서 문자로 맞춘다
    docs = docs[docs.released.between("2020-01-01", "2025-12-31")].drop_duplicates(["kind", "code", "id"])
    save(docs[["kind", "code", "date", "id", "released", "text"]], "documents_text.parquet")
