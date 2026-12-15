"""Метрики этапа 2: вердикт против разметки, NDCG@3 по позиции целевой фичи, бутстреп."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ndcg3_from_position(position: float) -> float:
    """NDCG@3 при одной целевой фиче: 1 / log2(p + 1), если p ≤ 3, иначе 0.

    Идеальная выдача — целевая фича на 1-й позиции (IDCG = 1).
    """
    if position is None or np.isnan(position) or position > 3:
        return 0.0
    return float(1.0 / np.log2(position + 1))


def cohen_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Каппа Коэна для бинарных меток (быстрая версия для бутстрепа)."""
    po = float((y_true == y_pred).mean())
    p1t, p1p = float(y_true.mean()), float(y_pred.mean())
    pe = p1t * p1p + (1 - p1t) * (1 - p1p)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def verdict_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, weight: np.ndarray | None = None
) -> dict[str, float]:
    """y = 1 для not_ok. Accuracy (в т. ч. взвешенная по «Вес»), P/R/F1 по not_ok, каппа."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    kappa = cohen_kappa(y_true, y_pred)
    out = {
        "n": len(y_true),
        "accuracy": float((y_true == y_pred).mean()),
        "precision_not_ok": prec,
        "recall_not_ok": rec,
        "f1_not_ok": f1,
        "kappa": float(kappa),
    }
    if weight is not None:
        w = np.asarray(weight, dtype=float)
        out["accuracy_weighted"] = float((w * (y_true == y_pred)).sum() / w.sum())
    return out


def ndcg_metrics(true_pos: pd.Series, pred_pos: pd.Series) -> dict[str, float]:
    """MAE NDCG@3 (оценщик против разметки) и средние NDCG@3."""
    t = true_pos.map(ndcg3_from_position).to_numpy()
    p = pred_pos.map(ndcg3_from_position).to_numpy()
    return {
        "ndcg3_true": float(t.mean()),
        "ndcg3_pred": float(p.mean()),
        "mae_ndcg3": float(np.abs(t - p).mean()),
    }


def evaluate(df: pd.DataFrame, pred_col: str, pos_col: str | None = None) -> dict[str, float]:
    """Все метрики этапа 2 для предсказаний pred_col (1 = not_ok) и позиций pos_col."""
    m = verdict_metrics(df["y_not_ok"], df[pred_col], df["weight"])
    if pos_col is not None:
        true_pos = df["position"].where(df["position"] <= 3)
        m.update(ndcg_metrics(true_pos, df[pos_col]))
    return m


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    key: str,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Перцентильный 95% бутстреп-интервал: ресэмплинг запросов с возвращением."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = verdict_metrics(y_true[idx], y_pred[idx])[key]
        if not np.isnan(v):
            vals.append(v)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def metrics_table(
    df: pd.DataFrame,
    methods: dict[str, tuple[str, str | None]],
    n_boot: int = 1000,
    ci_for: tuple[str, ...] = ("accuracy", "recall_not_ok", "precision_not_ok", "kappa"),
) -> pd.DataFrame:
    """Таблица метрик с 95% бутстреп-интервалами. methods: имя → (pred_col, pos_col)."""
    rows = []
    for name, (pred_col, pos_col) in methods.items():
        row: dict[str, object] = {"method": name, **evaluate(df, pred_col, pos_col)}
        for key in ci_for:
            lo, hi = bootstrap_ci(df["y_not_ok"], df[pred_col], key, n_boot=n_boot)
            row[f"{key}_ci"] = f"[{lo:.3f}; {hi:.3f}]"
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")
