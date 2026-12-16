# Сервис LLM-судьи (ДЗ 4). Сборка: docker build -t search-judge .
# Запуск: docker run -p 8000:8000 -e GROQ_API_KEY -e JUDGE_OFFLINE=0 search-judge
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
ENV PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --group service --group eda

# Кэш ответов судьи монтируется томом; данные банка в образ не попадают.
ENV JUDGE_CACHE_DIR=/data/judge_cache JUDGE_OFFLINE=1
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import httpx; httpx.get('http://127.0.0.1:8000/health', timeout=3).raise_for_status()"
CMD ["uv", "run", "--no-sync", "uvicorn", "mlsd_course.hw4.service:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
