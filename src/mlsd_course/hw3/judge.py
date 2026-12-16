"""LLM-судья на Groq API (OpenAI-совместимый chat completions): оценки позиций топ-3, вердикт,
объяснение, уверенность.

Модель по умолчанию — `qwen/qwen3.8-27b` (бесплатный тариф Groq). Mistral API выбран ранее,
но бесплатный доступ к нему закрыт (ошибка 402), поэтому судья перенесён на Groq.

Каждый ответ API кэшируется на диск (ключ — провайдер, модель, версия промпта, запрос, интент,
выдача, номер повтора), поэтому повторный запуск ноутбука бесплатный. Клиент соблюдает лимиты
бесплатного тарифа: не больше RPM запросов и TPM токенов в минуту, повтор при 429 с учётом
retry-after.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

PROVIDER = "groq"
API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "qwen/qwen3.8-27b"
PROMPT_VERSION = "v1"
MAX_TOKENS = 1024

# Лимиты бесплатного тарифа Groq: запросов и токенов в минуту.
RPM = 10  # для qwen/qwen3.8-27b с декабря 2026 (раньше 30); см. документацию Groq
TPM = 8000

# Цены за 1 млн токенов (USD), прайс Groq на момент замера: вход, выход.
PRICES = {
    "qwen/qwen3.8-27b": (0.8, 4.0),
    "openai/gpt-oss-120b": (0.15, 0.75),
}

SYSTEM_PROMPT = """Ты — разметчик качества поиска в мобильном банке Альфа-Банка.
Клиент ввёл поисковый запрос. Команда поиска заранее определила интент запроса —
целевую фичу (раздел или функцию приложения), которую клиент должен увидеть в топ-3.
Тебе дают запрос, интент и топ-3 выдачи (названия фич по порядку).

Оцени каждую позицию топ-3:
- 2 — это и есть целевая фича интента. Названия могут отличаться написанием
  (е/э/ё, единственное/множественное число, регистр, дефис), но фича та же;
- 1 — смежная фича: связана с интентом по смыслу, но это другой раздел;
- 0 — не относится к интенту.

Вердикт: "ok", если хотя бы одна позиция получила 2; иначе "not_ok".
Оцениваешь соответствие выдачи интенту, а не формулировку запроса: даже короткий
или опечатанный запрос получает "ok", если целевая фича есть в топ-3.

Ответь строго JSON без пояснений вне JSON:
{"scores": [<оценка позиции 1>, ...], "verdict": "ok" | "not_ok",
 "explanation": "<1–2 предложения со ссылками на позиции, например «поз. 2»>",
 "confidence": <число от 0 до 1>}
Длина scores равна числу позиций в выдаче."""

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def build_user_message(query: str, intent: str, top3: list[str]) -> str:
    lines = [f"Запрос: «{query}»", f"Интент (целевая фича): «{intent}»", "Топ-3 выдачи:"]
    lines += [f"{i}. {f}" for i, f in enumerate(top3, start=1)]
    return "\n".join(lines)


def _cache_key(model: str, query: str, intent: str, top3: list[str], repeat: int) -> str:
    raw = json.dumps(
        [PROVIDER, PROMPT_VERSION, model, query, intent, top3, repeat], ensure_ascii=False
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def strip_reasoning(content: str) -> str:
    """Убирает блоки <think>…</think> и markdown-обёртку ```json, если они есть."""
    text = _THINK_RE.sub("", content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    return text


class RateLimiter:
    """Скользящее окно в минуту: не больше rpm запросов и tpm токенов (с запасом)."""

    def __init__(self, rpm: int = RPM, tpm: int = TPM) -> None:
        self.rpm = rpm
        self.tpm = int(tpm * 0.9)
        self.events: deque[tuple[float, int]] = deque()
        self.lock = threading.Lock()
        self.paused_until = 0.0

    def acquire(self, est_tokens: int) -> None:
        while True:
            with self.lock:
                now = time.time()
                while self.events and now - self.events[0][0] >= 60:
                    self.events.popleft()
                used = sum(t for _, t in self.events)
                ok = (
                    now >= self.paused_until
                    and len(self.events) < self.rpm
                    and used + est_tokens <= self.tpm
                )
                if ok:
                    self.events.append((now, est_tokens))
                    return
                waits = [max(self.paused_until - now, 0.0)]
                if self.events and (len(self.events) >= self.rpm or used + est_tokens > self.tpm):
                    waits.append(60 - (now - self.events[0][0]) + 0.1)
                wait = max(max(waits), 0.1)
            time.sleep(wait)

    def pause(self, seconds: float) -> None:
        with self.lock:
            self.paused_until = max(self.paused_until, time.time() + seconds)


def _retry_after_s(resp: httpx.Response | None) -> float | None:
    if resp is None:
        return None
    val = resp.headers.get("retry-after")
    if val:
        try:
            return float(val)
        except ValueError:
            pass
    return None


@dataclass
class GroqClient:
    """Минимальный клиент Groq chat completions с ограничением частоты, повторами и кэшем."""

    cache_dir: Path
    api_key: str | None = None
    max_retries: int = 10
    timeout: float = 90.0
    offline: bool = False  # True — только кэш, без обращений к API
    limiter: RateLimiter = field(default_factory=RateLimiter)

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_key = self.api_key or os.environ.get("GROQ_API_KEY")
        self.api_calls = 0
        self.tokens_used = 0
        self._lock = threading.Lock()

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"groq_{key}.json"

    def chat(self, model: str, query: str, intent: str, top3: list[str], repeat: int) -> dict:
        path = self._path(_cache_key(model, query, intent, top3, repeat))
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if self.offline or not self.api_key:
            raise RuntimeError(f"Нет ответа в кэше и нет доступа к API: {query!r}")
        body = {
            "model": model,
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_message(query, intent, top3)},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        delay = 2.0
        for _attempt in range(self.max_retries):
            self.limiter.acquire(700)
            t0 = time.time()
            try:
                resp = httpx.post(API_URL, json=body, headers=headers, timeout=self.timeout)
            except httpx.HTTPError:
                resp = None
            if resp is not None and resp.status_code == 200:
                data = resp.json()
                usage = data.get("usage", {})
                record = {
                    "provider": PROVIDER,
                    "model": model,
                    "resolved_model": data.get("model"),
                    "prompt_version": PROMPT_VERSION,
                    "query": query,
                    "intent": intent,
                    "top3": top3,
                    "repeat": repeat,
                    "content": data["choices"][0]["message"].get("content") or "",
                    "finish_reason": data["choices"][0].get("finish_reason"),
                    "usage": usage,
                    "latency_s": round(time.time() - t0, 3),
                }
                with self._lock:
                    self.api_calls += 1
                    self.tokens_used += int(usage.get("total_tokens", 0))
                path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
                return record
            if resp is not None and resp.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"Groq API {resp.status_code}: {resp.text[:300]}")
            wait = _retry_after_s(resp)
            if wait is None:
                wait = delay * (1 + random.random())
            if resp is not None and resp.status_code == 429 and wait > 600:
                raise RuntimeError(
                    f"Groq API 429: дневной лимит, retry-after {wait:.0f} с ({query!r})"
                )
            self.limiter.pause(min(wait, 120))
            time.sleep(min(wait, 120))
            delay *= 2
        raise RuntimeError(f"Groq API: исчерпаны повторы для {query!r}")


def parse_answer(content: str, n_positions: int) -> dict:
    """Разбор и самопроверка ответа: формат, длина оценок, согласованность вердикта."""
    out = {"valid": False, "consistent": False, "scores": None, "verdict": None}
    try:
        obj = json.loads(strip_reasoning(content))
        scores = [int(s) for s in obj["scores"]]
        verdict = str(obj["verdict"]).strip()
        conf = float(obj["confidence"]) if "confidence" in obj else np.nan
    except (ValueError, KeyError, TypeError):
        return out
    # Уверенность обязательна и должна лежать в [0, 1]; иначе ответ невалиден и уходит человеку.
    ok_format = (
        len(scores) == n_positions
        and all(s in (0, 1, 2) for s in scores)
        and verdict in ("ok", "not_ok")
        and 0.0 <= conf <= 1.0
    )
    out.update(
        valid=ok_format,
        scores=scores,
        verdict=verdict,
        confidence=conf,
        explanation=str(obj.get("explanation", "")),
        consistent=ok_format and ((2 in scores) == (verdict == "ok")),
    )
    return out


def judge_row(
    client: GroqClient,
    model: str,
    query: str,
    intent: str,
    top3: list[str],
    repeats: int = 3,
    conf_threshold: float = 0.7,
) -> dict:
    """Вердикт по одной выдаче: большинство из repeats повторов, флаги эскалации."""
    if not top3:  # пустая выдача — not_ok без обращения к LLM
        return {
            "judge_pred": 1,
            "judge_pos": np.nan,
            "judge_scores": [],
            "judge_conf": 1.0,
            "judge_agree": 1.0,
            "judge_valid": True,
            "judge_escalate": False,
            "judge_explanation": "Пустая выдача: целевой фичи нет.",
            "judge_tokens_in": 0,
            "judge_tokens_out": 0,
            "judge_latency_s": 0.0,
            "judge_llm": False,
        }
    answers, tok_in, tok_out, lat = [], 0, 0, []
    for r in range(repeats):
        rec = client.chat(model, query, intent, top3, r)
        tok_in += rec["usage"].get("prompt_tokens", 0)
        tok_out += rec["usage"].get("completion_tokens", 0)
        lat.append(rec.get("latency_s", np.nan))
        answers.append(parse_answer(rec["content"], len(top3)))
    valid = [a for a in answers if a["valid"]]
    votes = Counter(a["verdict"] for a in valid)
    verdict = votes.most_common(1)[0][0] if votes else "not_ok"
    agree = votes[verdict] / repeats if votes else 0.0
    best = next((a for a in valid if a["verdict"] == verdict), None)
    scores = best["scores"] if best else []
    pos = next((i + 1 for i, s in enumerate(scores) if s == 2), np.nan)
    conf_model = float(np.nanmean([a["confidence"] for a in valid])) if valid else 0.0
    conf = conf_model * agree
    escalate = (
        len(valid) < repeats
        or not all(a["consistent"] for a in valid)
        or agree < 1.0
        or conf < conf_threshold
        or bool(np.isnan(conf))
    )
    return {
        "judge_pred": int(verdict == "not_ok"),
        "judge_pos": float(pos),
        "judge_scores": scores,
        "judge_conf": conf,
        "judge_agree": agree,
        "judge_valid": len(valid) == repeats,
        "judge_escalate": bool(escalate),
        "judge_explanation": best.get("explanation", "") if best else "",
        "judge_tokens_in": tok_in,
        "judge_tokens_out": tok_out,
        "judge_latency_s": float(np.nanmean(lat)),
        "judge_llm": True,
    }


def judge_frame(
    df: pd.DataFrame,
    client: GroqClient,
    model: str = DEFAULT_MODEL,
    repeats: int = 1,
    workers: int = 2,
) -> pd.DataFrame:
    """Прогон судьи по таблице (query, intent, top3_list); результат с тем же индексом."""

    def _one(row: pd.Series) -> dict:
        top3 = [str(f) for f in row["top3_list"]]  # из parquet приходит numpy-массив
        return judge_row(client, model, row["query"], row["intent"], top3, repeats)

    rows = [row for _, row in df.iterrows()]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_one, rows))
    return pd.DataFrame(results, index=df.index)


def cost_usd(tokens_in: int, tokens_out: int, model: str) -> float:
    p_in, p_out = PRICES.get(model, (np.nan, np.nan))
    return tokens_in / 1e6 * p_in + tokens_out / 1e6 * p_out
