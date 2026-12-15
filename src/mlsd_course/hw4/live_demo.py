"""Проверка сервиса на реальном API: несколько живых вызовов Groq через запущенный сервис.

Берёт N запросов отложенной части, которых нет в кэше ДЗ 3 (поровну ok и not_ok, разные
интенты), отправляет их в POST /judge и сравнивает вердикт с разметкой.
Запросы банка уходят во внешний API Groq; в отчёт пишутся только интент, метка, вердикт,
задержка и токены, без текста запроса.

Запуск (сервис должен работать с JUDGE_OFFLINE=0 и ключом GROQ_API_KEY):
    uv run python -m mlsd_course.hw4.live_demo --url http://127.0.0.1:8000 --n 4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx
import pandas as pd

from mlsd_course.hw3.data import read_labels
from mlsd_course.hw4.load_test import cached_payloads

ROOT = Path(__file__).resolve().parents[3]
LABELS = ROOT / "data" / "processed" / "alfa" / "labels.parquet"
OUT = ROOT / "reports" / "hw4" / "live_calls.json"


def pick(n: int, seed: int = 7) -> pd.DataFrame:
    df = read_labels(LABELS)
    seen = {p["query"] for p in cached_payloads()}
    pool = df[(df["split"] == "holdout") & ~df["query"].isin(seen) & (df["n_results"] > 0)]
    pool = pool.sample(frac=1, random_state=seed)
    half = n // 2
    ok = pool[pool["target"] == "ok"].drop_duplicates("intent").head(n - half)
    bad = pool[(pool["target"] == "not_ok") & ~pool["intent"].isin(ok["intent"])]
    bad = bad.drop_duplicates("intent").head(half)
    return pd.concat([ok, bad])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=4)
    args = parser.parse_args()
    sample = pick(args.n)
    rows = []
    with httpx.Client(base_url=args.url, timeout=180) as client:
        for _, r in sample.iterrows():
            t0 = time.perf_counter()
            body = {"query": r["query"], "intent": r["intent"], "top3": r["top3_list"]}
            res = client.post("/judge", json=body).json()
            rows.append(
                {
                    "intent": r["intent"],
                    "label": r["target"],
                    "verdict": res["verdict"],
                    "match": res["verdict"] == r["target"],
                    "b0_verdict": res["b0_verdict"],
                    "escalate": res["escalate"],
                    "confidence": res["confidence"],
                    "source": res["source"],
                    "tokens_in": res["tokens_in"],
                    "tokens_out": res["tokens_out"],
                    "service_latency_s": res["latency_s"],
                    "client_latency_s": round(time.perf_counter() - t0, 3),
                    "error": res["error"],
                }
            )
            print(rows[-1], flush=True)
        health = client.get("/health").json()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": health["model"],
        "api_calls": sum(r["source"] == "api" for r in rows),
        "n": len(rows),
        "matches": sum(r["match"] for r in rows),
        "tokens": sum(r["tokens_in"] + r["tokens_out"] for r in rows),
        "calls": rows,
    }
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
