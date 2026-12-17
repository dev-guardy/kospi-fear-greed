# 공포 매수와 환희 매도

코스피 개별 종목의 투자심리와 매수 이후 한 달의 수익률 (데이터분석언어 팀프로젝트 8조)

"공포에 사고 환희에 팔아라"라는 말이 코스피 개별 종목에서도 통하는지 확인한 프로젝트입니다. 종목토론 글, 기사 제목, 증권사 리포트 105,789건을 LLM으로 읽고 수급, 가격, 시장 통계와 합쳐 종목마다 주간 공포·환희 지수를 만들었습니다. 지수의 가중치와 기준은 2020~2021년 자료로 정했고, 2022~2025년에 나온 신호로 매매 성과를 쟀습니다.

![분석 절차](results/figures/fig00_workflow.png)

## 주요 결과

코스피가 최근 고점보다 10% 이상 내려온 시기에 나온 신호 92건(66종목)을 다음 거래일 시가에 사서 한 달 뒤 종가에 판 결과입니다. 매수와 매도 비용을 각각 0.15%씩 뺐습니다.

| | 거래 | 평균 순수익률 | 중앙값 | 이익 거래 |
|---|---:|---:|---:|---:|
| 공포 매수 | 74건 | **+4.34%** | +3.45% | 47건 (63.5%) |
| 환희 매수 | 18건 | **+2.49%** | −0.75% | 7건 (38.9%) |
| 차이 | | +1.85%p | +4.19%p | +24.6%p |
| 차이의 95% 구간 | | −5.58 ~ +11.75%p | | −15.18 ~ +58.44%p |

![거래별 수익률](results/figures/fig07_return_distribution.png)

- 공포 신호 뒤의 매수는 평균, 중앙값, 이익 비율이 모두 환희 신호 뒤의 매수보다 높았습니다.
- 삼성전자, SK하이닉스, 현대차의 연중 고점과 저점 18쌍에서 환희 점수는 모두 고점 쪽이 높았습니다.
- 성과를 가른 조건은 시장 국면이었습니다. 시장 조건 없이 712건을 모두 사면 환희 쪽 평균이 2.63%p 높지만, 코스피가 크게 내린 뒤에는 공포 쪽이 앞섰습니다. 낙폭 기준을 0%에서 −12.5%까지 바꾼 결과는 `results/tables/21_market_condition.csv`에 있습니다.
- 공포 매수 +4.34% 가운데 +3.63%는 같은 기간 코스피가 오른 몫입니다. 공포 신호는 어떤 종목을 살지보다 **언제 살지**를 정하는 데 쓸모가 있었습니다.
- 전 종목의 심리를 평균한 값에서도 같은 방향이 나타났습니다. 코스피가 10% 이상 내린 국면에서 공포가 우세했던 13주 뒤 한 달 동안 코스피는 평균 +5.13%, 나머지 14주 뒤에는 +1.73%였습니다(차이의 95% 구간 −0.77 ~ +6.84%p, `30_market_timing.csv`).

| 시장 낙폭 기준에 따른 변화 | 수익이 나온 곳 |
|---|---|
| ![](results/figures/fig12_market_condition.png) | ![](results/figures/fig13_return_source.png) |

## 실행 방법

API 키 없이 바로 돌아갑니다. 빈 폴더에서 시작해 수집, 판독 결과 연결, 분석, 발표자료 수치 대조까지 **10분 안팎**이 걸립니다. 대부분은 사이트에 부담을 주지 않으려고 요청 사이를 띄우는 시간입니다.

### Docker

```bash
git clone https://github.com/dev-guardy/kospi-fear-greed.git
cd kospi-fear-greed
docker compose up app          # 처음 한 번은 이미지를 만드느라 2~3분 더 걸립니다
```

끝에 아래 문구가 나오면 발표자료와 같은 결과가 만들어진 것입니다.

```
[대조] 발표자료 수치 61개 중 61개 일치
```

표는 `results/tables`, 그림은 `results/figures`에 저장됩니다. 노트북으로 보려면 `docker compose up notebook`을 실행하고 http://localhost:8888 을 엽니다.

### Python

```bash
python3.12 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Python 3.12.8에서 작업했습니다. 그림의 한글은 나눔고딕, Apple SD Gothic Neo, 맑은 고딕 중 설치된 글꼴을 씁니다.

### 수집을 건너뛰고 실행

함께 제출한 `분석데이터_8조.zip`을 이 폴더에 풀면 `data/raw`가 채워져 분석부터 실행할 수 있습니다. 1분이 채 걸리지 않습니다.

```bash
docker compose run --rm app python main.py analyze check
```

### 단계와 옵션

| 명령 | 하는 일 | 시간 | API 키 |
|---|---|---|---|
| `python main.py` | 수집 → 판독 연결 → 분석 → 대조 | 약 10분 | 없음 |
| `python main.py analyze check` | 이미 모은 자료로 분석과 대조만 | 1분 이내 | 없음 |
| `python main.py collect read --docs 2022-06` | 원하는 달의 기사, 토론 글, 리포트 수집 | 달마다 3~5분 | 없음 |
| `python main.py collect read --docs all` | 2020~2025년 문서 전체 수집 | 여러 시간 | 없음 |
| `python main.py collect --fresh` | 검색량, 재무제표, 표본 명부를 API로 새로 수집 | 약 1분 추가 | 네이버, DART |
| `python main.py read --new 50` | 수집한 문서 중 판독하지 않은 50건을 LLM으로 판독 | 1분 이내 | OpenRouter |
| `python main.py read --retest 96` | 출처마다 96건을 LLM에 다시 물어 일치율 계산 | 1~2분 | OpenRouter |
| `pytest -q` | 계산식과 시점 처리 테스트 13개 | 10초 | 없음 |

Docker에서는 앞에 `docker compose run --rm app`을 붙입니다.

```bash
docker compose run --rm app python main.py read --new 50
docker compose run --rm app pytest -q
```

이미 받은 파일은 건너뛰므로 중간에 끊겨도 다시 실행하면 이어집니다. `--fresh`는 `data/raw`에 `sample100.csv`, `search_index.parquet`, `dart_financials.parquet`이 없을 때 받으므로, 다시 받으려면 이 세 파일을 먼저 지웁니다.

## API 키

기본 실행에는 필요 없습니다. 키가 있어야 얻을 수 있는 자료는 저희가 받은 결과를 `data/provided`에 넣어 두었습니다. 그 부분까지 직접 수집하거나 LLM 판독을 실행해 보려면 `.env`를 만들고 값을 채웁니다.

```bash
cp .env.example .env
```

```
OPENROUTER_API_KEY=
OPENROUTER_MODEL=deepseek/deepseek-v4-flash
NAVER_CLIENT_ID=
NAVER_CLIENT_SECRET=
DART_API_KEY=
ECOS_API_KEY=
```

| 변수 | 쓰는 곳 | 발급받는 곳 | 없을 때 |
|---|---|---|---|
| `OPENROUTER_API_KEY` | LLM 문서 판독 (`--new`, `--retest`) | https://openrouter.ai/keys (유료, 소액 충전 필요) | 저장된 판독 결과 사용 |
| `OPENROUTER_MODEL` | 판독 모델 | 기본값 그대로 두면 분석에 쓴 모델 | `deepseek/deepseek-v4-flash` |
| `NAVER_CLIENT_ID`, `NAVER_CLIENT_SECRET` | 기업명 검색량 (`--fresh`) | https://www.ncloud.com 에서 NAVER API HUB의 검색어 트렌드 신청 | 저장된 검색량 사용 |
| `DART_API_KEY` | 재무제표와 표본 100종목 명부 (`--fresh`) | https://opendart.fss.or.kr 에서 인증키 신청 (무료) | 저장된 재무제표와 명부 사용 |
| `ECOS_API_KEY` | 금리, 신용융자, 예탁금 | https://ecos.bok.or.kr/api (무료) | 공개 예제 키 `sample`로 10행씩 나누어 수집 |

`.env`는 `.gitignore`에 들어 있어 커밋되지 않습니다. Docker로 실행할 때도 같은 파일을 읽습니다. 키가 필요한 옵션을 키 없이 실행하면 어떤 값이 비었는지 알려주고 멈춥니다.

## 폴더 구조

```
kospi-fear-greed/
├── main.py                  전체 실행
├── collect/                 1단계: 수집과 LLM 판독
│   ├── market.py            시세, 투자자별 순매수, 검색량, 재무제표, 공공 통계
│   ├── documents.py         기사 제목, 종목토론 글, 리포트, 기업명 연결
│   ├── llm_scoring.py       프롬프트, 응답 검사, 재판독
│   └── common.py            요청 간격, 재시도, 이어 받기
├── src/                     2단계: 분석
│   ├── prices.py            시세 정제, RSI, 52주 위치, 이상 회전율
│   ├── documents.py         범주 → 점수 환산, 7일·30일 집계
│   ├── weekly_panel.py      종목 x 주 패널 결합
│   ├── sentiment_index.py   네 성분, 12개 규칙 비교, 주간 점수
│   ├── return_model.py      한 달 수익률 릿지 회귀
│   ├── signals.py           종목 신호와 강한 신호 판정
│   ├── backtest.py          다음 시가 매수, 보유자 비교, 블록 부트스트랩
│   ├── extra_analysis.py    상관, 연중 고저점, 주차 고정효과, 분류모형
│   ├── robustness.py        시장 조건, 점수 기준, 비용, 극단 거래, 시장 평균 심리 점검
│   ├── figures.py           그림
│   ├── analysis.py          분석 순서
│   └── check.py             발표자료 수치 대조
├── notebooks/analysis.ipynb 결과 요약 노트북 (실행 결과 포함)
├── tests/                   계산식과 시점 처리 테스트
├── data/
│   ├── provided/            API 키가 있어야 얻는 결과 (3.6MB, 저장소에 포함)
│   ├── raw/                 수집한 자료 (실행하면 생김, 커밋하지 않음)
│   └── README.md            데이터 명세
└── results/                 표 31개, 그림 17개
```

## 데이터

| 자료 | 출처 | 범위 |
|---|---|---|
| 전 종목 일별 시세, 시가총액 | marcap (한국거래소 시세) | 2019~2025, 당시 코스피 1,018종목 |
| 코스피 지수, 수정주가, 투자자별 순매수 | 네이버 증권 | 2019~2025 |
| 종목토론 글 | 네이버 증권 | 38,728건, 102종목, 2021~2025 |
| 기사 제목 | 한국경제 일별 사이트맵 | 63,572건, 845종목, 2020~2025 |
| 증권사 리포트 | 네이버 증권 | 3,489건, 71종목, 2021~2025 |
| 금리, 신용융자, 예탁금 | 한국은행 ECOS | 2019~2025 |
| 유로 기준환율, VIX | ECB, Cboe | 2019~2025 |
| 기업명 검색량 | 네이버 검색어 트렌드 | 102종목, 2020~2025 |
| 재무제표 | 금융감독원 OpenDART | 100종목, 2020~2025 |

변수 정의와 파일별 열 설명은 [data/README.md](data/README.md)에 정리했습니다. 글과 기사 원문은 저작권이 있어 저장소에 넣지 않았고, 판독 결과와 문서 번호만 있습니다. 원문은 `collect` 단계에서 각 사이트로부터 다시 받습니다.

## 결과 그림

| 투자심리 변수의 순위상관 (2020~2021) | 평균 환희 점수와 코스피 |
|---|---|
| ![](results/figures/fig01_correlation.png) | ![](results/figures/fig16_index_history.png) |

| 송원산업과 DB금융투자의 지수 성분 (2024.09.13) | 같은 날 산 두 종목의 한 달 |
|---|---|
| ![](results/figures/fig04_index_parts.png) | ![](results/figures/fig06_case_path.png) |

| 대형 3사 연중 고점과 저점의 환희 점수 차이 | 보유기간별 성과 |
|---|---|
| ![](results/figures/fig08_high_low.png) | ![](results/figures/fig10_horizons.png) |

## 재현할 때 알아둘 점

**LLM 판독 결과는 저장된 것을 씁니다.** temperature를 0으로 두어도 같은 문서의 점수가 조금씩 달라집니다. 288건을 다시 물었을 때 점수의 상관은 0.73, 방향이 같은 비율은 75.7%였습니다. 다시 판독하면 신호가 바뀔 수 있어 `data/provided/llm_results.parquet`을 분석의 입력으로 고정했습니다. `--new`로 판독한 결과는 `data/raw/llm_results_new.parquet`에 따로 저장됩니다.

**토론 글은 시간이 지나면 일부가 사라집니다.** 작성자가 지운 글은 다시 받을 수 없습니다. 여섯 달을 골라 다시 받아 보니 판독 결과가 있는 글의 82%를 찾을 수 있었습니다. 기사 제목은 2022년 6월 한 달을 다시 받아 802건 중 800건을 찾았습니다. 수집한 문서 중 몇 건에 저장된 판독 결과가 있는지는 실행할 때마다 화면에 나옵니다.

**marcap 원 저장소가 닫혔습니다.** 2026년 12월 현재 `FinanceData/marcap`이 열리지 않아 같은 커밋을 가진 포크에서 받습니다. 파일의 git 해시를 확인해서 분석에 쓴 것과 다르면 사용하지 않습니다.

**한국경제는 요청이 몰리면 한동안 접속을 막습니다.** 3초에 한 번만 요청하게 했고, 막히면 뉴스 수집을 건너뛰고 나머지를 계속합니다. 분석 결과는 달라지지 않으며 몇 시간 뒤 다시 실행하면 남은 달부터 받습니다.

**수집이 끝나면 빠진 자료가 없는지 확인합니다.** 시세와 통계의 행 수가 예상과 다르거나 결측이 있으면 `[확인 필요]`와 함께 파일 이름이 나옵니다. 그 파일만 지우고 다시 실행하면 됩니다.

## 역할

| 이름 | 담당 |
|---|---|
| 김동휘 (팀장) | 연구 설계, LLM 판독 기준, 지수 설계, 발표 |
| 홍지원 | 주가 자료, 거래일·체결가 검산, 고정효과 회귀 |
| 이해민 | 종목·주 패널 결합, 공공자료, 데이터 명세, 보고서 |
| 소운룡 | 모형 비교, 시각화, 결과 재현 |
