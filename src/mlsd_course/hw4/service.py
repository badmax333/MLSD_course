"""HTTP-сервис LLM-судьи (FastAPI).

Ручки:
- GET  /health — состояние, настройки и счётчики;
- POST /judge  — вердикт по одной выдаче;
- POST /batch  — пакетный прогон: вердикты, R3, NDCG@3 и просадки против базового прогона.

Запуск: uv run uvicorn mlsd_course.hw4.service:app --port 8000
Настройки — переменные окружения JUDGE_* (см. pipeline.Settings).
"""

from __future__ import annotations

import time
import uuid

from fastapi import FastAPI
from pydantic import BaseModel, Field

from mlsd_course.hw4.pipeline import JudgePipeline

app = FastAPI(title="AI-оценщик поисковой выдачи", version="0.4.0")
pipeline = JudgePipeline()


class JudgeRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="Текст запроса клиента")
    intent: str = Field(..., min_length=1, max_length=200, description="Интент запроса")
    top3: list[str] = Field(..., max_length=3, description="Топ-3 выдачи по порядку")


class BatchItem(JudgeRequest):
    baseline_position: float | None = Field(
        default=None, ge=1, description="Позиция в базовом прогоне; null — не было в топ-3"
    )


class BatchRequest(BaseModel):
    run_id: str | None = None
    items: list[BatchItem] = Field(..., min_length=1, max_length=1000)


class JudgeResponse(BaseModel):
    verdict: str
    target_position: float | None
    ndcg3: float
    scores: list[int]
    explanation: str
    confidence: float
    escalate: bool
    b0_verdict: str
    source: str  # cache | api | sim | rule | fallback
    model: str | None
    prompt_version: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_s: float
    error: str | None


class BatchResult(JudgeResponse):
    drop: bool | None


class BatchSummary(BaseModel):
    run_id: str | None
    n: int
    r3: float | None
    ndcg3: float | None
    not_ok: int
    escalated: int
    drops: int
    tokens: int
    cost_usd: float
    latency_s: float


class BatchResponse(BaseModel):
    summary: BatchSummary
    results: list[BatchResult]


# /health — async: отвечает, даже когда все потоки пула заняты ожиданием LLM.
@app.get("/health")
async def health() -> dict:
    s = pipeline.settings
    return {
        "status": "ok",
        "backend": s.backend,
        "offline": s.offline,
        "model": s.model,
        "repeats": s.repeats,
        "uptime_s": round(time.time() - pipeline.started, 1),
        "stats": pipeline.stats,
    }


@app.post("/judge", response_model=JudgeResponse)
def judge(req: JudgeRequest) -> dict:
    return pipeline.judge(req.query, req.intent, req.top3)


@app.post("/batch", response_model=BatchResponse)
def batch(req: BatchRequest) -> dict:
    items = [
        {**it.model_dump(exclude={"baseline_position"}), "baseline_position": it.baseline_position}
        if "baseline_position" in it.model_fields_set
        else it.model_dump(exclude={"baseline_position"})
        for it in req.items
    ]
    return pipeline.batch(items, run_id=req.run_id or uuid.uuid4().hex[:8])
