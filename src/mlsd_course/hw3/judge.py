"""LLM-судья на Mistral API: оценки позиций топ-3, вердикт, объяснение, уверенность.

Каждый ответ API кэшируется на диск (ключ — модель, версия промпта, запрос, интент,
выдача, номер повтора), поэтому повторный запуск ноутбука бесплатный.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

API_URL = "https://api.mistral.ai/v1/chat/completions"
PROMPT_VERSION = "v1"

# Цены за 1 млн токенов (USD), прайс Mistral на момент замера: вход, выход.
PRICES = {
    "mistral-small-latest": (0.1, 0.3),
    "mistral-medium-latest": (0.4, 2.0),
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


def build_user_message(query: str, intent: str, top3: list[str]) -> str:
    lines = [f"Запрос: «{query}»", f"Интент (целевая фича): «{intent}»", "Топ-3 выдачи:"]
    lines += [f"{i}. {f}" for i, f in enumerate(top3, start=1)]
    return "\n".join(lines)


def _cache_key(model: str, query: str, intent: str, top3: list[str], repeat: int) -> str:
    raw = json.dumps([PROMPT_VERSION, model, query, intent, top3, repeat], ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


@dataclass
class MistralClient:
    """Минимальный клиент chat completions с повторами при 429/5xx и кэшем на диске."""

    cache_dir: Path
    api_key: str | None = None
    max_retries: int = 8
    timeout: float = 60.0
    offline: bool = False  # True — только кэш, без обращений к API

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_key = self.api_key or os.environ.get("MISTRAL_API_KEY")
        self.api_calls = 0

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def chat(self, model: str, query: str, intent: str, top3: list[str], repeat: int) -> dict:
        path = self._path(_cache_key(model, query, intent, top3, repeat))
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if self.offline or not self.api_key:
            raise RuntimeError(f"Нет ответа в кэше и нет доступа к API: {query!r}")
        body = {
            "model": model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_message(query, intent, top3)},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        delay = 2.0
        for _attempt in range(self.max_retries):
            t0 = time.time()
            try:
                resp = httpx.post(API_URL, json=body, headers=headers, timeout=self.timeout)
            except httpx.HTTPError:
                resp = None
            if resp is not None and resp.status_code == 200:
                data = resp.json()
                record = {
                    "model": model,
                    "resolved_model": data.get("model"),
                    "prompt_version": PROMPT_VERSION,
                    "query": query,
                    "intent": intent,
                    "top3": top3,
                    "repeat": repeat,
                    "content": data["choices"][0]["message"]["content"],
                    "usage": data.get("usage", {}),
                    "latency_s": round(time.time() - t0, 3),
                }
                self.api_calls += 1
                path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
                return record
            if resp is not None and resp.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"Mistral API {resp.status_code}: {resp.text[:300]}")
            retry_after = resp.headers.get("retry-after") if resp is not None else None
            wait = float(retry_after) if retry_after else delay * (1 + random.random())
            time.sleep(min(wait, 60))
            delay *= 2
        raise RuntimeError(f"Mistral API: исчерпаны повторы для {query!r}")


def parse_answer(content: str, n_positions: int) -> dict:
    """Разбор и самопроверка ответа: формат, длина оценок, согласованность вердикта."""
    out = {"valid": False, "consistent": False, "scores": None, "verdict": None}
    try:
        obj = json.loads(content)
        scores = [int(s) for s in obj["scores"]]
        verdict = str(obj["verdict"]).strip()
        conf = float(obj.get("confidence", np.nan))
    except (ValueError, KeyError, TypeError):
        return out
    ok_format = (
        len(scores) == n_positions
        and all(s in (0, 1, 2) for s in scores)
        and verdict in ("ok", "not_ok")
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
    client: MistralClient,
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
    client: MistralClient,
    model: str = "mistral-small-latest",
    repeats: int = 3,
    workers: int = 4,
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
