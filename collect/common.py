"""수집 공통 함수: 재시도 요청, 본문 정리, 병렬 실행, 저장"""
import html
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import pandas as pd
import requests

from src.config import PROVIDED, RAW

# 사이트별 요청 간격(초). 한국경제는 초당 여러 번 요청하면 429를 돌려주고 한동안 막는다.
INTERVAL = {"www.hankyung.com": 3.0, "ecos.bok.or.kr": 0.2, "stock.naver.com": 0.1}
next_turn, blocked = {}, {}
turn_lock = threading.Lock()
local = threading.local()


def session():
    """스레드마다 연결 하나를 만들어 계속 쓴다"""
    if not hasattr(local, "session"):
        local.session = requests.Session()
        local.session.headers.update({"User-Agent": "Mozilla/5.0", "Referer": "https://stock.naver.com/"})
    return local.session


def wait_turn(host):
    """같은 사이트에 보내는 요청끼리 INTERVAL만큼 떨어지도록 기다린다"""
    with turn_lock:
        now = time.monotonic()
        turn = max(now, next_turn.get(host, now))
        next_turn[host] = turn + INTERVAL.get(host, 0.1)
    time.sleep(turn - now)


class Blocked(Exception):
    """사이트가 요청을 막은 경우. 우회하지 않고 수집을 멈춘다."""


def get(url, params=None, tries=5):
    """실패하면 간격을 늘려 다시 요청한다. 429(요청 과다)가 두 번 나오면 그 사이트 수집을 그만둔다."""
    host = urlsplit(url).netloc
    refused = 0
    for i in range(tries):
        if blocked.get(host):
            raise Blocked(host)
        wait_turn(host)
        try:
            r = session().get(url, params=params, timeout=(5, 60))
            if r.status_code == 429:
                refused += 1
                blocked[host] = refused >= 2
                # 사이트가 알려 준 대기 시간을 따르고(최대 2분), 없으면 30초를 쉰다
                rest = r.headers.get("Retry-After", "")
                with turn_lock:
                    next_turn[host] = time.monotonic() + (min(int(rest), 120) if rest.isdigit() else 30)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(1.5 * 2 ** i)   # 1.5초, 3초, 6초, 12초


def in_parallel(work, items, label, workers=4):
    """요청이 몰리지 않게 4개씩만 동시에 처리하고 진행 상황을 출력"""
    items, results = list(items), []
    with ThreadPoolExecutor(workers) as pool:
        for i, r in enumerate(pool.map(work, items), 1):
            results.append(r)
            if i % max(1, len(items) // 5) == 0 and len(items) >= 20:
                print(f"    {label} {i:,}/{len(items):,}", flush=True)
    return results


def plain(text):
    """HTML 태그와 여분 공백 제거"""
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", str(text or ""))).split())


def save(table, name):
    """data/raw에 저장. 확장자에 따라 csv 또는 parquet"""
    path = RAW / name
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name("받는중_" + path.name)      # 중간에 끊긴 파일이 완성본으로 남지 않게 한다
    if path.suffix == ".csv":
        table.to_csv(partial, index=False, encoding="utf-8-sig")
    else:
        table.to_parquet(partial, index=False, compression="zstd")
    partial.replace(path)
    print(f"  저장 {name} ({len(table):,}행)", flush=True)


def monthly(start, end):
    """수집 기간을 달마다 끊는다: (시작일, 종료일)"""
    for month in pd.period_range(start, end, freq="M"):
        yield max(pd.Timestamp(start), month.start_time), min(pd.Timestamp(end), month.end_time.normalize())


def keep_part(kind, first, last, work):
    """한 달치를 받을 때마다 data/raw/parts에 저장한다. 도중에 멈추면 다음 실행에서 남은 달부터 이어 받는다."""
    path = RAW / "parts" / f"{kind}_{first:%Y%m%d}_{last:%Y%m%d}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = work()
        partial = path.with_suffix(".tmp")
        part.to_parquet(partial, index=False, compression="zstd")
        partial.replace(path)
        print(f"    {kind} {first:%Y-%m} {len(part):,}건", flush=True)
    return pd.read_parquet(path)


def ready(name):
    """이미 받은 파일은 다시 받지 않는다"""
    return (RAW / name).exists()


def use_provided(source, name):
    """API 키가 필요한 자료는 저장소에 넣어 둔 결과를 그대로 쓴다"""
    path = PROVIDED / source
    save(pd.read_csv(path, dtype={"code": str}) if path.suffix == ".csv" else pd.read_parquet(path), name)
