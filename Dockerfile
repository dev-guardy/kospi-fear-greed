FROM python:3.12.8-slim

# 그림에 쓰는 한글 글꼴(나눔고딕)
RUN apt-get update && apt-get install -y --no-install-recommends fonts-nanum && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
ENV PYTHONUNBUFFERED=1 TZ=Asia/Seoul
CMD ["python", "main.py"]
