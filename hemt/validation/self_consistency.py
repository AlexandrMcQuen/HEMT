"""
Самосогласованность экстракции и компактной модели.

Шаг 4.5 (раздел 4.5) — обратная верификация. После полной экстракции
(параcитов RLC, ёмкостей, Rs/Rg/Rd, ловушек, тепловой подцепи) **из
извлечённых** параметров реконструируется Y-матрица и сравнивается
с исходно измеренной. Это даёт прямую оценку «насколько модель + экстракция
самосогласованы».

Метрики
-------
* ``y_rmse``      — стандартизированная RMS ошибка по всем (i, j, ω);
* ``s_rmse``      — RMS ошибка по S-параметрам (после обратного преобразования);
* ``per_port_db`` — погрешности |Sij|, дБ для отчёта;
* ``max_freq_violation`` — частота, на которой ошибка наибольшая.

Контрольные пороги (диссертация, таб. 4.x)
------------------------------------------
| Уровень            | y_rmse / mean(|Y|)  | трактовка                  |
|--------------------|---------------------|----------------------------|
| < 1 %              | excellent           | публикационное качество    |
| 1 – 3 %            | good                | пригодно для PA / LNA      |
| 3 – 8 %            | acceptable          | для предварительных оценок |
| > 8 %              | inconsistent        | требуется уточнить модель  |

Использование
-------------
.. code-block:: python

    from hemt.validation.self_consistency import (
        reconstruct_y_from_parasitics,
        self_consistency_report,
    )
    report = self_consistency_report(
        freq_hz, y_measured,
        parasitics, capacitances,
    )
    assert report.is_consistent  # < 8 %

Метод не требует TCAD/измерений — он замыкает экстракцию-сборку на самой себе.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import skrf as rf

from hemt.core.equivalent_circuit import ParasiticElements
from hemt.extraction.capacitance import CapacitanceSet
from hemt.io.synthetic_sparams import (
    compose_measured_y,
    y_intrinsic_cold_fet,
    y_shunt_from_caps,
    z_series_from_rl,
)
from hemt.io.synthetic_sparams import IntrinsicColdFET

__all__ = [
    "SelfConsistencyReport",
    "reconstruct_y_from_parasitics",
    "self_consistency_report",
    "y_to_s",
    "consistency_class",
]

EXCELLENT_TOL = 0.01
GOOD_TOL = 0.03
ACCEPTABLE_TOL = 0.08


@dataclass(frozen=True)
class SelfConsistencyReport:
    """Результат самосогласованной верификации Y vs reconstructed Y."""

    y_rmse_relative: float
    y_max_relative: float
    s_rmse_relative: float
    max_violation_freq_hz: float
    rmse_per_element: dict[str, float]
    consistency_class: str
    n_freq_points: int

    @property
    def is_consistent(self) -> bool:
        """True, если суммарная ошибка ниже порога ``acceptable``."""
        return self.y_rmse_relative < ACCEPTABLE_TOL

    @property
    def is_publication_grade(self) -> bool:
        return self.y_rmse_relative < EXCELLENT_TOL

    def to_dict(self) -> dict:
        return {
            "y_rmse_relative": self.y_rmse_relative,
            "y_max_relative": self.y_max_relative,
            "s_rmse_relative": self.s_rmse_relative,
            "max_violation_freq_hz": self.max_violation_freq_hz,
            "rmse_per_element": dict(self.rmse_per_element),
            "consistency_class": self.consistency_class,
            "n_freq_points": self.n_freq_points,
            "is_consistent": self.is_consistent,
            "is_publication_grade": self.is_publication_grade,
        }


def consistency_class(rmse_rel: float) -> str:
    """Классификатор качества согласованности по RMSE (отн.)."""
    if rmse_rel < EXCELLENT_TOL:
        return "excellent"
    if rmse_rel < GOOD_TOL:
        return "good"
    if rmse_rel < ACCEPTABLE_TOL:
        return "acceptable"
    return "inconsistent"


def _y_to_s_2x2(y: np.ndarray, z0: float = 50.0) -> np.ndarray:
    """Y → S для 2-портовой матрицы (по частотам)."""
    n = y.shape[0]
    s = np.zeros_like(y)
    g = 1.0 / z0
    for i in range(n):
        yk = y[i]
        # S = (Y0 − Y) (Y0 + Y)⁻¹ для 2-port:  Y0 = G·I
        a = g * np.eye(2) - yk
        b = g * np.eye(2) + yk
        s[i] = a @ np.linalg.inv(b)
    return s


def y_to_s(y: np.ndarray, z0: float = 50.0) -> np.ndarray:
    """Универсальная Y → S; принимает (n,2,2) или (2,2,n)."""
    arr = np.asarray(y, dtype=complex)
    if arr.shape[1:] == (2, 2):
        return _y_to_s_2x2(arr, z0)
    if arr.shape[:2] == (2, 2):
        return _y_to_s_2x2(np.transpose(arr, (2, 0, 1)), z0).transpose(1, 2, 0)
    raise ValueError(f"unsupported Y-shape {arr.shape}")


def reconstruct_y_from_parasitics(
    freq_hz: np.ndarray,
    parasitics: ParasiticElements,
    intrinsic: CapacitanceSet | IntrinsicColdFET,
) -> np.ndarray:
    """
    Реконструировать Y-матрицу cold-FET из извлечённых параметров.

    Прямая модель::

        Y_recon = Y_open(Cpg, Cpd, Cpgd) +
                  ((Z_series(Rg+Rs, Rd+Rs, Lg, Ld)) + Y_intrinsic⁻¹)⁻¹

    где ``Y_intrinsic`` — π-схема Cgs/Cgd/Cds, а Z_series — две диагональные
    последовательные ветви (Rg+Rs)+jωLg и (Rd+Rs)+jωLd. Источник истока
    «делится» между двумя ветвями (обе видят Rs последовательно).

    Args:
        freq_hz: Частоты, Гц.
        parasitics: ``ParasiticElements`` из extract_parasitic_elements.
        intrinsic: Внутренние ёмкости (CapacitanceSet или IntrinsicColdFET).

    Returns:
        Y-матрица ``(n_freq, 2, 2)``, готовая к сравнению с измеренной.
    """
    if isinstance(intrinsic, CapacitanceSet):
        intr = IntrinsicColdFET(
            cgs_f=intrinsic.cgs_f,
            cgd_f=intrinsic.cgd_f,
            cds_f=intrinsic.cds_f,
            lg_int_h=parasitics.lg_int_h,
        )
    else:
        intr = intrinsic

    y_open = y_shunt_from_caps(
        freq_hz, parasitics.cpg_f, parasitics.cpd_f, parasitics.cpgd_f
    )
    z_series = z_series_from_rl(
        freq_hz,
        parasitics.rg_ohm + parasitics.rs_ohm,  # Rs последовательно с Rg
        parasitics.rd_ohm + parasitics.rs_ohm,  # Rs последовательно с Rd
        parasitics.lg_ext_h,
        parasitics.ld_h,
    )
    y_int = y_intrinsic_cold_fet(freq_hz, intr)
    return compose_measured_y(y_int, y_open, z_series)


def _frequency_mean_abs_y(y: np.ndarray) -> float:
    """Средняя ⟨|Y|⟩ по всем элементам и частотам."""
    return float(np.mean(np.abs(y)))


def self_consistency_report(
    freq_hz: np.ndarray,
    y_measured: np.ndarray,
    parasitics: ParasiticElements,
    intrinsic: CapacitanceSet | IntrinsicColdFET,
    z0: float = 50.0,
) -> SelfConsistencyReport:
    """
    Полный отчёт самосогласованности.

    Сравнивает ``y_measured`` с реконструированной ``Y_recon`` по нескольким
    метрикам (RMSE по Y, RMSE по S, поэлементные ошибки, частота max ошибки).

    Args:
        freq_hz: Частоты, Гц.
        y_measured: Исходно измеренная (или TCAD) Y, (n,2,2).
        parasitics: Извлечённые паразиты.
        intrinsic: Извлечённые внутренние ёмкости.
        z0: Опорное сопротивление S-параметров.

    Returns:
        ``SelfConsistencyReport`` с метриками и классификацией.
    """
    y_meas = np.asarray(y_measured, dtype=complex)
    if y_meas.shape[1:] != (2, 2):
        raise ValueError(f"y_measured must be (n,2,2); got {y_meas.shape}")

    y_recon = reconstruct_y_from_parasitics(freq_hz, parasitics, intrinsic)

    # Глобальная относительная RMSE по всем элементам и частотам
    diff = y_recon - y_meas
    norm = _frequency_mean_abs_y(y_meas)
    if norm == 0:
        raise ValueError("measured Y is identically zero")
    y_rmse_rel = float(np.sqrt(np.mean(np.abs(diff) ** 2)) / norm)
    y_max_rel = float(np.max(np.abs(diff)) / norm)

    # Поэлементная RMSE
    rmse_per_element = {}
    labels = [("y11", 0, 0), ("y12", 0, 1), ("y21", 1, 0), ("y22", 1, 1)]
    for label, i, j in labels:
        d = y_recon[:, i, j] - y_meas[:, i, j]
        scale = float(np.mean(np.abs(y_meas[:, i, j]))) or 1e-12
        rmse_per_element[label] = float(np.sqrt(np.mean(np.abs(d) ** 2)) / scale)

    # Частота max ошибки
    err_per_freq = np.sqrt(np.mean(np.abs(diff) ** 2, axis=(1, 2)))
    idx_max = int(np.argmax(err_per_freq))
    f_max = float(np.asarray(freq_hz)[idx_max])

    # S-параметры
    s_meas = y_to_s(y_meas, z0)
    s_recon = y_to_s(y_recon, z0)
    s_diff = s_recon - s_meas
    s_norm = _frequency_mean_abs_y(s_meas) or 1e-12
    s_rmse_rel = float(np.sqrt(np.mean(np.abs(s_diff) ** 2)) / s_norm)

    return SelfConsistencyReport(
        y_rmse_relative=y_rmse_rel,
        y_max_relative=y_max_rel,
        s_rmse_relative=s_rmse_rel,
        max_violation_freq_hz=f_max,
        rmse_per_element=rmse_per_element,
        consistency_class=consistency_class(y_rmse_rel),
        n_freq_points=int(len(freq_hz)),
    )
