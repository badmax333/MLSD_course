"""Бейзлайны этапа 2.

Б0 — без ML: выдача ok, если название ожидаемой фичи есть в топ-3 (точное совпадение).
Б1 — без LLM: TF-IDF-похожесть (символьные n-граммы) и порог, подобранный на dev.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics.pairwise import cosine_similarity

from mlsd_course.hw3.data import INTENT_FEATURE, normalize_text


def _first_match(top3: list[str], expected: str) -> float:
    for i, feature in enumerate(top3[:3], start=1):
        if feature == expected:
            return float(i)
    return np.nan


def b0_predict(df: pd.DataFrame, use_dictionary: bool = False) -> pd.DataFrame:
    """Б0. По умолчанию ожидаемая фича = название интента (листа), сравнение без регистра.

    use_dictionary=True — ожидаемая фича из ручного справочника INTENT_FEATURE с нормализацией
    (проверка согласованности разметки, а не честный бейзлайн).
    """
    if use_dictionary:
        expected = df["intent"].map(INTENT_FEATURE).map(normalize_text)
        tops = df["top3_list"].map(lambda t: [normalize_text(f) for f in t])
    else:
        expected = df["intent"].str.lower()
        tops = df["top3_list"].map(lambda t: [f.lower() for f in t])
    pos = pd.Series(
        [_first_match(t, e) for t, e in zip(tops, expected, strict=True)], index=df.index
    )
    return pd.DataFrame({"pos": pos, "pred": pos.isna().astype(int)}, index=df.index)


class TfidfBaseline:
    """Б1: похожесть «источник ↔ фича» по символьным n-граммам (устойчиво к опечаткам).

    source='query' — запрос против фичи (как в EDA на прокси);
    source='intent' — название интента против фичи.
    Позиция считается целевой, если похожесть ≥ порога; порог подбираем на dev по каппе.
    """

    def __init__(self, source: str = "intent", ngram_range: tuple[int, int] = (2, 4)) -> None:
        self.source = source
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range)
        self.threshold = 0.5

    def _texts(self, df: pd.DataFrame) -> pd.Series:
        col = "query_norm" if self.source == "query" else "intent"
        return df[col].map(normalize_text)

    def fit(self, dev: pd.DataFrame) -> TfidfBaseline:
        features = sorted({normalize_text(f) for t in dev["top3_list"] for f in t})
        self.vec.fit([*features, *self._texts(dev).unique()])
        sims = self.similarities(dev)
        grid = np.round(np.arange(0.05, 1.0, 0.01), 2)
        best = (-np.inf, 0.5)
        for th in grid:
            pred = self._predict_from_sims(sims, th)["pred"]
            k = cohen_kappa_score(dev["y_not_ok"], pred)
            if k > best[0]:
                best = (k, th)
        self.threshold = float(best[1])
        self.dev_kappa = float(best[0])
        return self

    def similarities(self, df: pd.DataFrame) -> list[list[float]]:
        src = self.vec.transform(self._texts(df))
        out = []
        for i, top3 in enumerate(df["top3_list"]):
            if not top3:
                out.append([])
                continue
            feats = self.vec.transform([normalize_text(f) for f in top3[:3]])
            out.append(cosine_similarity(src[i], feats).ravel().tolist())
        return out

    @staticmethod
    def _predict_from_sims(sims: list[list[float]], th: float) -> pd.DataFrame:
        pos = []
        for s in sims:
            hits = [i + 1 for i, v in enumerate(s) if v >= th]
            pos.append(float(hits[0]) if hits else np.nan)
        pos_s = pd.Series(pos)
        return pd.DataFrame({"pos": pos_s, "pred": pos_s.isna().astype(int)})

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        out = self._predict_from_sims(self.similarities(df), self.threshold)
        out.index = df.index
        return out
