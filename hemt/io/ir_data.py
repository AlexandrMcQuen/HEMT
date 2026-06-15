"""
Загрузка данных ИК-термографии.

Шаг 1.6 — CSV с переходной температурой или стационарным ΔT.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

__all__ = ["IR_COLUMNS", "load_ir_csv", "save_ir_csv"]


IR_COLUMNS = ("time_s", "delta_t_c", "power_w")


def load_ir_csv(path: str | Path) -> pd.DataFrame:
    """
    Загрузить данные ИК-термографии.

    Столбцы:
        time_s: Время, с (0 для стационарного измерения).
        delta_t_c: Приращение температуры канала, °C.
        power_w: Рассеиваемая мощность, Вт.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"IR csv not found: {file_path}")
    df = pd.read_csv(file_path)
    missing = [c for c in IR_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"IR csv missing columns: {missing}")
    return df


def save_ir_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Сохранить DataFrame ИК-данных."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out
