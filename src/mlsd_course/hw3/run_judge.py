"""Прогон LLM-судьи (Groq, qwen/qwen3.8-27b) на выборке отложенной части.

Ответы кэшируются на диск в data/processed/alfa/judge_cache_groq/.
Бесплатный тариф Groq для этого ключа даёт 100 запросов в сутки на модель, поэтому выборка
уменьшена (до 4 ok и 5 not_ok на интент) и используется 1 повтор вместо 3.

Запуск: python -m mlsd_course.hw3.run_judge
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mlsd_course.hw3.data import load_labels, rename_target, sample_for_judge, split_dev_holdout
from mlsd_course.hw3.judge import DEFAULT_MODEL, GroqClient, judge_frame

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "alfa" / "search_labels.xlsx"
OUT = ROOT / "data" / "processed" / "alfa"
CACHE = OUT / "judge_cache_groq"

MAIN_MODEL = DEFAULT_MODEL
REPEATS = 1
N_OK = 4  # на интент; исходный план — 25 ok и 20 not_ok (308 запросов)
N_NOT_OK = 5


def prepare() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Чистая таблица с разбиением и выборка для судьи; сохраняет parquet."""
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_labels(RAW)
    df["split"] = split_dev_holdout(df)
    df.to_parquet(OUT / "labels.parquet")
    sample = sample_for_judge(df[df["split"] == "holdout"], n_ok=N_OK, n_not_ok=N_NOT_OK)
    sample.to_parquet(OUT / "judge_sample.parquet")
    return df, sample


def main() -> None:
    _, sample = prepare()
    client = GroqClient(CACHE)
    res = judge_frame(sample, client, MAIN_MODEL, repeats=REPEATS, workers=2)
    print(
        f"{MAIN_MODEL}: {len(res)} строк, новых вызовов API: {client.api_calls}, "
        f"токенов: {client.tokens_used}"
    )
    renamed = rename_target(sample[sample["target"] == "ok"])
    res_ren = judge_frame(renamed, client, MAIN_MODEL, repeats=1, workers=2)
    print(
        f"переименование: {len(res_ren)} строк, всего новых вызовов: {client.api_calls}, "
        f"токенов: {client.tokens_used}"
    )


if __name__ == "__main__":
    main()
