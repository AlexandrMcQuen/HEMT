"""
Экстракция нелинейных ёмкостей Cgs, Cgd, Cds.

Шаг 1.4 (раздел 2.4):
    - малый сигнал: разложение π-эквивалента из Y-матрицы;
    - зарядовая модель: Cij = ∂Qi/∂Vj;
    - двухчастотные гармоники (научная новизна №3).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Callable, Sequence

import numpy as np
import skrf as rf

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "CapacitanceSet",
    "HarmonicTone",
    "LinearChargeModel",
    "pi_caps_from_y",
    "caps_from_intrinsic_y",
    "caps_from_charge_derivatives",
    "harmonic_cap_extraction",
    "extract_capacitances_from_cold",
]


@dataclass(frozen=True)
class CapacitanceSet:
    """Набор ёмкостей HEMT в точке смещения."""

    cgs_f: float
    cgd_f: float
    cds_f: float
    vgs_v: float
    vds_v: float
    method: str

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass(frozen=True)
class HarmonicTone:
    """
    Гармонический тон при HB-измерении.

    Attributes:
        freq_hz: Частота тона, Гц.
        vgs_ac_v: Комплексная амплитуда Vgs(ω).
        vds_ac_v: Комплексная амплитуда Vds(ω).
        ig_ac_a: Комплексная амплитуда тока затвора на этой частоте.
        id_ac_a: Комплексная амплитуда тока стока на этой частоте.
    """

    freq_hz: float
    vgs_ac_v: complex
    vds_ac_v: complex
    ig_ac_a: complex
    id_ac_a: complex


@dataclass(frozen=True)
class LinearChargeModel:
    """
    Линейная зарядовая модель π-типа (cold-FET).

    Qgs = (cgs + cgd) Vgs − cgd Vds
    Qds = (cds + cgd) Vds − cgd Vgs
    """

    cgs_f: float
    cgd_f: float
    cds_f: float

    def qgs(self, vgs_v: float, vds_v: float) -> float:
        return (self.cgs_f + self.cgd_f) * vgs_v - self.cgd_f * vds_v

    def qgd(self, vgs_v: float, vds_v: float) -> float:
        return self.cgd_f * (vds_v - vgs_v)

    def qds(self, vgs_v: float, vds_v: float) -> float:
        return (self.cds_f + self.cgd_f) * vds_v - self.cgd_f * vgs_v


def _omega_scalar(freq_hz: float) -> float:
    return 2.0 * np.pi * freq_hz


def pi_caps_from_y(y: NDArray, omega: float) -> tuple[float, float, float]:
    """
    Извлечь Cgs, Cgd, Cds из одной Y-матрицы 2×2 π-эквивалента.

    Y11 = jω(Cgs+Cgd), Y22 = jω(Cgd+Cds), Y12 = −jωCgd.

    Args:
        y: Y-матрица 2×2.
        omega: Угловая частота, рад/с.

    Returns:
        (cgs_f, cgd_f, cds_f).
    """
    if omega <= 0:
        raise ValueError("omega must be positive")
    cgd = float(-np.imag(y[0, 1]) / omega)
    cgs = float(np.imag(y[0, 0]) / omega - cgd)
    cds = float(np.imag(y[1, 1]) / omega - cgd)
    return cgs, cgd, cds


def caps_from_intrinsic_y(
    freq_hz: NDArray,
    y_intrinsic: NDArray,
    freq_point_hz: float | None = None,
    vgs_v: float = 0.0,
    vds_v: float = 0.0,
) -> CapacitanceSet:
    """
    Малый сигнал: ёмкости из деэмбеддированной Y cold-FET.

    Args:
        freq_hz: Вектор частот.
        y_intrinsic: Y-матрица (n_freq, 2, 2).
        freq_point_hz: Частота извлечения; по умолчанию 10 ГГц.
        vgs_v: Точка смещения Vgs.
        vds_v: Точка смещения Vds.

    Returns:
        CapacitanceSet.
    """
    if freq_point_hz is None:
        freq_point_hz = 10e9
    idx = int(np.argmin(np.abs(freq_hz - freq_point_hz)))
    omega = _omega_scalar(float(freq_hz[idx]))
    cgs, cgd, cds = pi_caps_from_y(y_intrinsic[idx], omega)
    return CapacitanceSet(
        cgs_f=cgs,
        cgd_f=cgd,
        cds_f=cds,
        vgs_v=vgs_v,
        vds_v=vds_v,
        method="intrinsic_y",
    )


def caps_from_charge_derivatives(
    qgs: Callable[[float, float], float],
    qgd: Callable[[float, float], float],
    qds: Callable[[float, float], float],
    vgs_v: float,
    vds_v: float,
    dv: float = 1e-3,
) -> CapacitanceSet:
    """
    Ёмкости как производные зарядов Cij = ∂Qi/∂Vj (центральная разность).

    Для π-модели:
        Cgs = ∂Qgs/∂Vgs,  Cgd = −∂Qgs/∂Vds,  Cds = ∂Qds/∂Vds.

    Args:
        qgs, qgd, qds: Функции зарядов Qgs(Vgs,Vds), Qgd, Qds.
        vgs_v, vds_v: Точка смещения.
        dv: Шаг для численного дифференцирования, В.

    Returns:
        CapacitanceSet.
    """
    dQgs_dVgs = (qgs(vgs_v + dv, vds_v) - qgs(vgs_v - dv, vds_v)) / (2 * dv)
    dQgs_dVds = (qgs(vgs_v, vds_v + dv) - qgs(vgs_v, vds_v - dv)) / (2 * dv)
    dQds_dVgs = (qds(vgs_v + dv, vds_v) - qds(vgs_v - dv, vds_v)) / (2 * dv)
    dQds_dVds = (qds(vgs_v, vds_v + dv) - qds(vgs_v, vds_v - dv)) / (2 * dv)

    cgd = float(0.5 * (-dQgs_dVds - dQds_dVgs))
    cgs = float(dQgs_dVgs - cgd)
    cds = float(dQds_dVds - cgd)
    _ = qgd

    return CapacitanceSet(
        cgs_f=cgs,
        cgd_f=cgd,
        cds_f=cds,
        vgs_v=vgs_v,
        vds_v=vds_v,
        method="charge_derivatives",
    )


def _solve_2x2_complex(a11, a12, a21, a22, b1, b2) -> tuple[complex, complex]:
    det = a11 * a22 - a12 * a21
    if abs(det) < 1e-30:
        raise ValueError("singular 2x2 system in harmonic_cap_extraction")
    x1 = (b1 * a22 - b2 * a12) / det
    x2 = (a11 * b2 - a21 * b1) / det
    return x1, x2


def harmonic_cap_extraction(
    tones: Sequence[HarmonicTone],
    vgs_v: float = 0.0,
    vds_v: float = 0.0,
) -> CapacitanceSet:
    """
    Двухчастотная гармоническая экстракция Cgs и Cgd (научная новизна №3).

    Для каждого тона ω_k:
        Ig_k = jω_k [ Cgs Vg_k + Cgd (Vg_k − Vd_k) ]
        Id_k = jω_k [ Cds Vd_k + Cgd (Vd_k − Vg_k) ]

    Минимум два тона для затвора (Cgs, Cgd) и один для стока (Cds),
    либо два тона с разной Vd-возбуждением.

    Args:
        tones: Список HarmonicTone (≥2).
        vgs_v: DC Vgs.
        vds_v: DC Vds.

    Returns:
        CapacitanceSet с method='harmonic_two_tone'.
    """
    if len(tones) < 2:
        raise ValueError("harmonic_cap_extraction requires at least 2 tones")

    t1, t2 = tones[0], tones[1]
    w1 = _omega_scalar(t1.freq_hz)
    w2 = _omega_scalar(t2.freq_hz)

    a11 = 1j * w1 * t1.vgs_ac_v
    a12 = 1j * w1 * (t1.vgs_ac_v - t1.vds_ac_v)
    a21 = 1j * w2 * t2.vgs_ac_v
    a22 = 1j * w2 * (t2.vgs_ac_v - t2.vds_ac_v)
    cgs_c, cgd_c = _solve_2x2_complex(a11, a12, a21, a22, t1.ig_ac_a, t2.ig_ac_a)

    # Cds из первого тона по уравнению стока
    denom_d = 1j * w1 * t1.vds_ac_v
    cross = 1j * w1 * (t1.vds_ac_v - t1.vgs_ac_v)
    if abs(denom_d) < 1e-30:
        t_d = tones[1]
        w_d = _omega_scalar(t_d.freq_hz)
        denom_d = 1j * w_d * t_d.vds_ac_v
        cross = 1j * w_d * (t_d.vds_ac_v - t_d.vgs_ac_v)
        id_ac = t_d.id_ac_a
    else:
        id_ac = t1.id_ac_a

    if abs(denom_d) < 1e-30:
        raise ValueError("drain AC excitation too small to extract Cds")

    cds_c = (id_ac - cross * cgd_c) / denom_d

    return CapacitanceSet(
        cgs_f=float(np.real(cgs_c)),
        cgd_f=float(np.real(cgd_c)),
        cds_f=float(np.real(cds_c)),
        vgs_v=vgs_v,
        vds_v=vds_v,
        method="harmonic_two_tone",
    )


def extract_capacitances_from_cold(
    intrinsic_net: rf.Network,
    vgs_v: float = 0.0,
    vds_v: float = 0.0,
    freq_point_hz: float = 10e9,
) -> CapacitanceSet:
    """
    Извлечь ёмкости из деэмбеддированной intrinsic-сети cold-FET.

    Args:
        intrinsic_net: Деэмбеддированный cold-FET (scikit-rf Network).
        vgs_v, vds_v: Точка смещения.
        freq_point_hz: Частота извлечения.

    Returns:
        CapacitanceSet.
    """
    return caps_from_intrinsic_y(
        intrinsic_net.frequency.f,
        intrinsic_net.y,
        freq_point_hz=freq_point_hz,
        vgs_v=vgs_v,
        vds_v=vds_v,
    )
