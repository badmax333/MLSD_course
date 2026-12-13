"""Предобработка разметки команды Альфа-Банка и разбиение dev / отложенная часть.

Формат исходного xlsx: лист = интент; колонки «Текст запроса», «Интент в Топ-3»
(«Да» / «Нет» / номер позиции ниже топ-3), «Топ-3» (фичи через « / »), «Вес».
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SKIP_SHEETS = {"Шаблон"}

# Название целевой фичи в выдаче для каждого интента (листа). У двух интентов
# название листа не совпадает с названием фичи: «сервис» / «сервисы», «Кэшбек» / «Кэшбэк».
INTENT_FEATURE = {
    "Кэшбэк и сервис": "Кэшбэк и сервисы",
    "Кэшбек и скидки": "Кэшбэк и скидки",
    "Пенсия": "Пенсия",
    "Открыть инвесткопилку": "Открыть инвесткопилку",
    "Мои продукты": "Мои продукты",
    "Подключить Alfa Pay": "Подключить Alfa Pay",
    "Альфа-Смарт": "Альфа-Смарт",
}

_SPACES = re.compile(r"\s+")


def normalize_text(text: object) -> str:
    """Нижний регистр, ё → е, обрезка и схлопывание пробелов."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    return _SPACES.sub(" ", str(text).lower().replace("ё", "е")).strip()


def parse_top3(cell: object) -> list[str]:
    """«Фича A / Фича B / Фича C» → ['Фича A', 'Фича B', 'Фича C']; пусто → []."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    return [part.strip() for part in str(cell).split("/") if part.strip()]


def query_type(query_norm: str, n_results: int) -> str:
    """Грубый тип запроса для анализа ошибок."""
    if n_results == 0:
        return "пустая выдача"
    n_tokens = len(query_norm.split())
    if n_tokens == 1:
        return "1 слово"
    if n_tokens <= 3:
        return "2–3 слова"
    return "4+ слов"


def load_labels(path: str | Path) -> pd.DataFrame:
    """Читает xlsx и возвращает чистую таблицу: строка = запрос в интенте."""
    sheets = pd.read_excel(path, sheet_name=None, dtype={"Интент в Топ-3": str})
    frames = []
    for intent, df in sheets.items():
        if intent in SKIP_SHEETS or df.empty:
            continue
        df = df.rename(
            columns={
                "Текст запроса": "query",
                "Интент в Топ-3": "intent_in_top3_raw",
                "Топ-3": "top3_raw",
                "Вес": "weight",
            }
        )
        df["intent"] = intent
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)

    out["query"] = out["query"].astype(str).str.strip()
    out["query_norm"] = out["query"].map(normalize_text)
    out["intent_in_top3_raw"] = out["intent_in_top3_raw"].astype(str).str.strip()
    out["top3_list"] = out["top3_raw"].map(parse_top3)
    out["n_results"] = out["top3_list"].map(len)
    out["target_feature"] = out["intent"].map(INTENT_FEATURE)

    def _position(row: pd.Series) -> float:
        raw = row["intent_in_top3_raw"]
        if raw == "Да":
            norm = [normalize_text(f) for f in row["top3_list"]]
            target = normalize_text(row["target_feature"])
            return float(norm.index(target) + 1) if target in norm else np.nan
        if raw.isdigit():
            return float(raw)
        return np.nan  # «Нет»: целевой фичи нет в выдаче

    out["position"] = out.apply(_position, axis=1)
    out["target"] = np.where(out["intent_in_top3_raw"] == "Да", "ok", "not_ok")
    out["y_not_ok"] = (out["target"] == "not_ok").astype(int)

    # Вес пуст только у пустых выдач: заполняем медианой интента и помечаем.
    out["weight_missing"] = out["weight"].isna()
    out["weight"] = out["weight"].fillna(out.groupby("intent")["weight"].transform("median"))

    out["qtype"] = [
        query_type(q, n) for q, n in zip(out["query_norm"], out["n_results"], strict=True)
    ]
    out["has_latin"] = out["query_norm"].str.contains(r"[a-z]", regex=True)
    cols = [
        "intent",
        "target_feature",
        "query",
        "query_norm",
        "intent_in_top3_raw",
        "position",
        "top3_list",
        "n_results",
        "weight",
        "weight_missing",
        "target",
        "y_not_ok",
        "qtype",
        "has_latin",
    ]
    return out[cols]


def split_dev_holdout(
    df: pd.DataFrame, dev_frac: float = 0.3, seed: int = 42, n_splits: int = 10
) -> pd.Series:
    """Разбиение по нормализованному тексту запроса со стратификацией по интенту и классу.

    Все строки одного query_norm (в том числе из разных интентов) попадают в одну часть.
    Возвращает Series со значениями 'dev' / 'holdout'.
    """
    strata = df["intent"] + "|" + df["target"]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    n_dev = round(dev_frac * n_splits)
    split = pd.Series("holdout", index=df.index)
    for i, (_, test_idx) in enumerate(sgkf.split(df, strata, groups=df["query_norm"])):
        if i < n_dev:
            split.iloc[test_idx] = "dev"
    return split


def read_labels(path: str | Path) -> pd.DataFrame:
    """Читает сохранённый parquet и возвращает top3_list как list[str]."""
    df = pd.read_parquet(path)
    df["top3_list"] = df["top3_list"].map(lambda xs: [str(x) for x in xs])
    return df


def sample_for_judge(
    holdout: pd.DataFrame, n_ok: int = 25, n_not_ok: int = 20, seed: int = 42
) -> pd.DataFrame:
    """Стратифицированная выборка отложенной части для судьи: по интенту и классу.

    Класс not_ok обогащён (в данных его ~15%), чтобы recall/precision по нему были оценимы.
    """
    parts = []
    for (_, target), g in holdout.groupby(["intent", "target"]):
        n = n_ok if target == "ok" else n_not_ok
        parts.append(g.sample(min(n, len(g)), random_state=seed))
    return pd.concat(parts).sort_index()


# Проверка устойчивости: целевая фича переименована (как при обновлении каталога).
# Разметка не меняется — фича та же, меняется только название в выдаче.
FEATURE_RENAMES = {
    "Кэшбэк и сервисы": "Сервисы и кешбэк",
    "Кэшбэк и скидки": "Скидки и кешбэк",
    "Пенсия": "Пенсионные выплаты",
    "Открыть инвесткопилку": "Инвестиционная копилка",
    "Мои продукты": "Все мои продукты",
    "Подключить Alfa Pay": "Альфа Пэй: подключение",
    "Альфа-Смарт": "Подписка Альфа Смарт",
}


def rename_target(df: pd.DataFrame) -> pd.DataFrame:
    """Копия df, где название целевой фичи в топ-3 заменено на FEATURE_RENAMES."""
    out = df.copy()

    def _swap(row: pd.Series) -> list[str]:
        target = normalize_text(row["target_feature"])
        new = FEATURE_RENAMES[row["target_feature"]]
        return [new if normalize_text(f) == target else f for f in row["top3_list"]]

    out["top3_list"] = out.apply(_swap, axis=1)
    return out
