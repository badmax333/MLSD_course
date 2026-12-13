"""Прогон LLM-судьи на выборке отложенной части (результаты кэшируются на диск).

Запуск: python -m mlsd_course.hw3.run_judge
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mlsd_course.hw3.data import load_labels, rename_target, sample_for_judge, split_dev_holdout
from mlsd_course.hw3.judge import MistralClient, judge_frame

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "alfa" / "search_labels.xlsx"
OUT = ROOT / "data" / "processed" / "alfa"
CACHE = OUT / "judge_cache"

MAIN_MODEL = "mistral-small-latest"
ALT_MODEL = "mistral-medium-latest"
ALT_SUBSET = 105  # 15 запросов на интент, 1 повтор


def prepare() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Чистая таблица с разбиением и выборка для судьи; сохраняет parquet."""
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_labels(RAW)
    df["split"] = split_dev_holdout(df)
    df.to_parquet(OUT / "labels.parquet")
    sample = sample_for_judge(df[df["split"] == "holdout"])
    sample.to_parquet(OUT / "judge_sample.parquet")
    return df, sample


def alt_subset(sample: pd.DataFrame) -> pd.DataFrame:
    per_intent = ALT_SUBSET // sample["intent"].nunique()
    return (
        sample.groupby("intent", group_keys=False)
        .apply(lambda g: g.sample(min(per_intent, len(g)), random_state=0))
        .sort_index()
    )


def main() -> None:
    _, sample = prepare()
    client = MistralClient(CACHE)
    res = judge_frame(sample, client, MAIN_MODEL, repeats=3, workers=3)
    print(f"{MAIN_MODEL}: {len(res)} строк, новых вызовов API: {client.api_calls}")
    res_alt = judge_frame(alt_subset(sample), client, ALT_MODEL, repeats=1, workers=3)
    print(f"{ALT_MODEL}: {len(res_alt)} строк, всего новых вызовов: {client.api_calls}")
    renamed = rename_target(sample[sample["target"] == "ok"])
    res_ren = judge_frame(renamed, client, MAIN_MODEL, repeats=1, workers=3)
    print(f"переименование: {len(res_ren)} строк, всего новых вызовов: {client.api_calls}")


if __name__ == "__main__":
    main()
