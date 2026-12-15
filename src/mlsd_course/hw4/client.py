"""Пример клиента сервиса. Запуск: uv run python -m mlsd_course.hw4.client [--url URL]

Запрос и выдача ниже выдуманы (иллюстрация), данные банка не используются.
"""

from __future__ import annotations

import argparse
import json

import httpx

EXAMPLE = {
    "query": "кэшбэк за кофе",
    "intent": "Кэшбек и скидки",
    "top3": ["Кэшбэк и скидки", "Кэшбэк и сервисы", "Мои продукты"],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=120) as client:
        print("GET /health:", json.dumps(client.get("/health").json(), ensure_ascii=False))
        r = client.post("/judge", json=EXAMPLE)
        print("POST /judge:", json.dumps(r.json(), ensure_ascii=False, indent=2))
        batch = {
            "run_id": "demo",
            "items": [
                {**EXAMPLE, "baseline_position": 1},
                {**EXAMPLE, "top3": ["Мои продукты", "Пенсия"], "baseline_position": 1},
            ],
        }
        r = client.post("/batch", json=batch)
        print("POST /batch:", json.dumps(r.json()["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
