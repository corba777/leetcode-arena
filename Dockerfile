FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY arena/ ./arena/
COPY detectors/ ./detectors/
COPY analysis/ ./analysis/
COPY leetcode_mcp/ ./leetcode_mcp/
COPY agent.py run_arena.py ui_arena.py ./

ENV PYTHONUNBUFFERED=1
EXPOSE 8501

ENTRYPOINT ["python", "run_arena.py"]
CMD ["--workers", "3", "--rounds", "20"]
