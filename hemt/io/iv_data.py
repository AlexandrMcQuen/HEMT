"""
Загрузка DC и pulsed I-V характеристик.

Шаг 1.5 — табличные данные Id(Vgs, Vds), gm, gds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "IV_COLUMNS",
    "load_iv_csv",
    "save_iv_csv",
    "compute_gm_vgs",
    "compute_gds_vds",
]


IV_COLUMNS = ("pulse_width_s", "vgs_v", "vds_v", "id_a")


def load_iv_csv(path: str | Path) -> pd.DataFrame:
    """
    Загрузить I-V / pulsed I-V из CSV.

    Ожидаемые столбцы: pulse_width_s, vgs_v, vds_v, id_a
    (pulse_width_s = 0 для квазистационарного DC).

    Args:
        path: Путь к CSV.

    Returns:
        DataFrame с обязательными столбцами.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"IV csv not found: {file_path}")
    df = pd.read_csv(file_path)
    missing = [c for c in IV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"IV csv missing columns: {missing}")
    return df


def save_iv_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Сохранить DataFrame I-V в CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def compute_gm_vgs(
    vgs_v: np.ndarray,
    id_a: np.ndarray,
) -> np.ndarray:
    """
    Численная крутизна gm = dId/dVgs.

    Args:
        vgs_v: Напряжения затвора, отсортированные по возрастанию.
        id_a: Ток стока.

    Returns:
        gm, См/м (или А/В), той же длины что vgs_v.
    """
    if len(vgs_v) < 2:
        raise ValueError("need at least 2 points for gm")
    return np.gradient(id_a, vgs_v)


def compute_gds_vds(
    vds_v: np.ndarray,
    id_a: np.ndarray,
) -> np.ndarray:
    """Выходная проводимость gds = dId/dVds."""
    if len(vds_v) < 2:
        raise ValueError("need at least 2 points for gds")
    return np.gradient(id_a, vds_v)
