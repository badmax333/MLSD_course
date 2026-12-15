"""Пайплайн инференса: вердикт по одной выдаче и пакетный прогон с метриками и просадками.

Источник вердикта (бэкенд):
- groq — LLM-судья ДЗ 3 (qwen/qwen3.8-27b) через Groq API с дисковым кэшем;
- sim — имитация вызова LLM для нагрузочного теста: задержка из реальных замеров, ответ из кэша
  или по правилу Б0, без обращения к API.

Если бэкенд недоступен (нет ответа в кэше в офлайн-режиме, ошибка API), сервис отвечает по
бейзлайну Б0 и ставит флаг эскалации: случай уходит человеку.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mlsd_course.hw3.data import INTENT_FEATURE, normalize_text
from mlsd_course.hw3.judge import (
    DEFAULT_MODEL,
    PROMPT_VERSION,
    GroqClient,
    RateLimiter,
    _cache_key,
    cost_usd,
    judge_row,
)
from mlsd_course.hw3.metrics import ndcg3_from_position

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE = ROOT / "data" / "processed" / "alfa" / "judge_cache_groq"

# Тревога по запросу (этап 4 дизайн-документа): целевая фича выпала из топ-3
# или NDCG@3 упал на 0,2 и больше относительно базового прогона.
NDCG_DROP = 0.2
FALLBACK_EXPLANATION = "LLM-судья недоступен: вердикт по Б0, нужна проверка человеком."


@dataclass
class Settings:
    """Настройки сервиса из переменных окружения."""

    backend: str = "groq"  # groq | sim
    offline: bool = True  # True — только кэш, без вызовов API
    model: str = DEFAULT_MODEL
    repeats: int = 1
    conf_threshold: float = 0.7
    cache_dir: Path = DEFAULT_CACHE
    rpm: int = 10  # бесплатный тариф Groq для qwen/qwen3.8-27b (документация на 15.12.2026)
    batch_workers: int = 8  # параллельных вызовов судьи внутри одного /batch
    tpm: int = 8000

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ.get
        return cls(
            backend=env("JUDGE_BACKEND", "groq"),
            offline=env("JUDGE_OFFLINE", "1") != "0",
            model=env("JUDGE_MODEL", DEFAULT_MODEL),
            repeats=int(env("JUDGE_REPEATS", "1")),
            conf_threshold=float(env("JUDGE_CONF_THRESHOLD", "0.7")),
            cache_dir=Path(env("JUDGE_CACHE_DIR", str(DEFAULT_CACHE))),
            rpm=int(env("JUDGE_RPM", "10")),
            batch_workers=int(env("JUDGE_BATCH_WORKERS", "8")),
            tpm=int(env("JUDGE_TPM", "8000")),
        )


def target_feature(intent: str) -> str:
    """Целевая фича интента: из справочника, иначе само название интента."""
    return INTENT_FEATURE.get(intent, intent)


def b0_position(intent: str, top3: list[str]) -> float:
    """Б0: позиция целевой фичи в топ-3 по точному совпадению после нормализации."""
    target = normalize_text(target_feature(intent))
    for i, feature in enumerate(top3[:3], start=1):
        if normalize_text(feature) == target:
            return float(i)
    return float("nan")


def _nan_to_none(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


@dataclass
class SimClient:
    """Имитация LLM для нагрузочного теста: задержка из реальных замеров, без вызовов API."""

    latencies: list[float]
    tokens: int = 510
    limiter: RateLimiter | None = None
    seed: int = 0
    _rng: random.Random = field(init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self.api_calls = 0

    def chat(self, model: str, query: str, intent: str, top3: list[str], repeat: int) -> dict:
        if self.limiter is not None:
            self.limiter.acquire(self.tokens)
        with self._lock:
            latency = self._rng.choice(self.latencies)
            self.api_calls += 1
        time.sleep(latency)
        pos = b0_position(intent, top3)
        scores = [2 if i + 1 == pos else 0 for i in range(len(top3))]
        verdict = "ok" if 2 in scores else "not_ok"
        content = json.dumps(
            {"scores": scores, "verdict": verdict, "explanation": "sim", "confidence": 0.9}
        )
        return {
            "content": content,
            "usage": {"prompt_tokens": self.tokens - 90, "completion_tokens": 90},
            "latency_s": latency,
        }


def cached_latencies(cache_dir: Path) -> list[float]:
    """Задержки реальных вызовов из кэша (только числа)."""
    out = []
    for path in Path(cache_dir).glob("groq_*.json"):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("latency_s") is not None:
            out.append(float(rec["latency_s"]))
    return out


class JudgePipeline:
    """Вердикт по выдаче: LLM-судья с самопроверкой, запасной путь — Б0 с эскалацией."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        s = self.settings
        if s.backend == "sim":
            lat = cached_latencies(s.cache_dir) or [0.86]
            limiter = RateLimiter(rpm=s.rpm, tpm=s.tpm) if s.rpm > 0 else None
            self.client: GroqClient | SimClient = SimClient(lat, limiter=limiter)
        else:
            self.client = GroqClient(
                s.cache_dir, offline=s.offline, limiter=RateLimiter(rpm=s.rpm, tpm=s.tpm)
            )
        self.started = time.time()
        self.stats = {"requests": 0, "cache": 0, "api": 0, "fallback": 0, "escalated": 0}
        self._lock = threading.Lock()

    def _source(self, query: str, intent: str, top3: list[str]) -> str:
        if isinstance(self.client, SimClient):
            return "sim"
        s = self.settings
        cached = all(
            self.client._path(_cache_key(s.model, query, intent, top3, r)).exists()
            for r in range(s.repeats)
        )
        return "cache" if cached else "api"

    def judge(self, query: str, intent: str, top3: list[str]) -> dict:
        """Вердикт по одной выдаче. Поля ответа описаны в service.JudgeResponse."""
        s = self.settings
        t0 = time.perf_counter()
        top3 = [str(f) for f in top3][:3]
        b0_pos = b0_position(intent, top3)
        source = self._source(query, intent, top3) if top3 else "rule"
        error = None
        try:
            res = judge_row(self.client, s.model, query, intent, top3, s.repeats, s.conf_threshold)
        except RuntimeError as exc:  # нет кэша в офлайне, исчерпаны повторы, ошибка API
            error = str(exc).split(":")[0]
            source = "fallback"
            res = {
                "judge_pred": int(np.isnan(b0_pos)),
                "judge_pos": b0_pos,
                "judge_scores": [],
                "judge_conf": 0.0,
                "judge_escalate": True,
                "judge_explanation": FALLBACK_EXPLANATION,
                "judge_tokens_in": 0,
                "judge_tokens_out": 0,
            }
        pos = res["judge_pos"]
        out_tok_in, out_tok_out = res["judge_tokens_in"], res["judge_tokens_out"]
        out = {
            "verdict": "not_ok" if res["judge_pred"] else "ok",
            "target_position": _nan_to_none(pos),
            "ndcg3": ndcg3_from_position(pos),
            "scores": list(res["judge_scores"]),
            "explanation": res["judge_explanation"],
            "confidence": round(float(res["judge_conf"]), 3),
            "escalate": bool(res["judge_escalate"]),
            "b0_verdict": "not_ok" if np.isnan(b0_pos) else "ok",
            "source": source,
            "model": s.model if source not in ("rule", "fallback") else None,
            "prompt_version": PROMPT_VERSION,
            "tokens_in": int(res["judge_tokens_in"]),
            "tokens_out": int(res["judge_tokens_out"]),
            "cost_usd": round(cost_usd(out_tok_in, out_tok_out, s.model), 6),
            "latency_s": round(time.perf_counter() - t0, 4),
            "error": error,
        }
        with self._lock:
            self.stats["requests"] += 1
            key = "fallback" if source == "fallback" else ("api" if source == "api" else "cache")
            self.stats[key] += 1
            self.stats["escalated"] += int(out["escalate"])
        return out

    def batch(
        self, items: list[dict], run_id: str | None = None, workers: int | None = None
    ) -> dict:
        """Пакетный прогон: вердикты, R3 и NDCG@3, просадки против базового прогона.

        Элемент: query, intent, top3 и необязательный baseline_position — позиция целевой
        фичи в базовом прогоне (null — фичи не было в топ-3).
        Элементы обрабатываются параллельно в workers потоках (по умолчанию batch_workers);
        порядок результатов совпадает с порядком элементов.
        """
        t0 = time.perf_counter()
        workers = workers or self.settings.batch_workers

        def one(item: dict) -> dict:
            res = self.judge(item["query"], item["intent"], item["top3"])
            drop = None
            if "baseline_position" in item:
                base_ndcg = ndcg3_from_position(
                    float("nan") if item["baseline_position"] is None else item["baseline_position"]
                )
                lost = base_ndcg > 0 and res["ndcg3"] == 0
                drop = bool(lost or base_ndcg - res["ndcg3"] >= NDCG_DROP)
            return {**res, "drop": drop}

        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(one, items))
        n = len(results)
        summary = {
            "run_id": run_id,
            "n": n,
            "r3": float(np.mean([r["verdict"] == "ok" for r in results])) if n else None,
            "ndcg3": float(np.mean([r["ndcg3"] for r in results])) if n else None,
            "not_ok": sum(r["verdict"] == "not_ok" for r in results),
            "escalated": sum(r["escalate"] for r in results),
            "drops": sum(bool(r["drop"]) for r in results),
            "tokens": sum(r["tokens_in"] + r["tokens_out"] for r in results),
            "cost_usd": round(sum(r["cost_usd"] for r in results), 6),
            "latency_s": round(time.perf_counter() - t0, 4),
        }
        return {"summary": summary, "results": results}
