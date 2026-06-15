"""
Генератор синтетических S-параметров для тестов деэмбеддинга.

Используется в шагах 1.2–1.3 для проверки алгоритмов без VNA.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import skrf as rf

from hemt.io.touchstone import network_from_s, network_from_y

__all__ = [
    "PadParasitics",
    "IntrinsicColdFET",
    "ForwardColdFETBias",
    "SyntheticDeembedSet",
    "SyntheticForwardColdFETSet",
    "build_synthetic_deembed_set",
    "build_forward_cold_fet_set",
    "build_forward_cold_fet_current_sweep",
]


@dataclass(frozen=True)
class PadParasitics:
    """Паразиты контактных площадок и линий (шунт + последовательная ветвь)."""

    cpg_f: float = 80e-15
    cpd_f: float = 60e-15
    cpgd_f: float = 5e-15
    rg_ohm: float = 1.5
    rd_ohm: float = 1.2
    lg_h: float = 45e-12
    ld_h: float = 35e-12


@dataclass(frozen=True)
class IntrinsicColdFET:
    """Внутренние ёмкости cold-FET (канал закрыт)."""

    cgs_f: float = 220e-15
    cgd_f: float = 75e-15
    cds_f: float = 40e-15
    lg_int_h: float = 0.0


@dataclass(frozen=True)
class ForwardColdFETBias:
    """
    Параметры forward-cold-FET точки смещения (для Dambrine extraction).

    Attributes:
        rs_int_ohm: «Истинное» сопротивление истока, которое экстрактор должен извлечь, Ом.
        rch_ohm: Канальное сопротивление под затвором, Ом (обычно ≪ Rs+Rg+Rd).
        eta: Идеальный фактор диодного перехода gate–channel.
        ig_a: Ток затвора в данной точке, А.
        temperature_k: Температура, K.
        cdiode_f: Опц. ёмкость диода gate–channel в forward-bias (для high-freq).
    """

    rs_int_ohm: float = 0.8
    rch_ohm: float = 0.0
    eta: float = 1.4
    ig_a: float = 5e-3
    temperature_k: float = 300.0
    cdiode_f: float = 0.0


@dataclass
class SyntheticDeembedSet:
    """Набор синтетических измерений open / short / cold_fet / load."""

    frequency: rf.Frequency
    open_net: rf.Network
    short_net: rf.Network
    cold_fet_net: rf.Network
    load_net: rf.Network
    intrinsic_y: np.ndarray
    pad_y_open: np.ndarray
    series_z: np.ndarray


@dataclass
class SyntheticForwardColdFETSet:
    """Forward-bias cold-FET для Dambrine: содержит истинные параметры + измерения."""

    frequency: rf.Frequency
    forward_net: rf.Network
    z_forward: np.ndarray
    bias: ForwardColdFETBias
    pad: PadParasitics
    true_rs_ohm: float
    true_rg_ohm: float
    true_rd_ohm: float
    true_rch_ohm: float


def _omega(freq_hz: np.ndarray) -> np.ndarray:
    return 2.0 * np.pi * freq_hz


def y_shunt_from_caps(
    freq_hz: np.ndarray,
    c11_f: float,
    c22_f: float,
    c12_f: float = 0.0,
) -> np.ndarray:
    """Построить Y-матрицу шунтовых ёмкостей 2-порта."""
    w = _omega(freq_hz)
    n = len(freq_hz)
    y = np.zeros((n, 2, 2), dtype=complex)
    y[:, 0, 0] = 1j * w * c11_f
    y[:, 1, 1] = 1j * w * c22_f
    y[:, 0, 1] = 1j * w * c12_f
    y[:, 1, 0] = y[:, 0, 1]
    return y


def z_series_from_rl(
    freq_hz: np.ndarray,
    r1: float,
    r2: float,
    l1_h: float,
    l2_h: float,
) -> np.ndarray:
    """Диагональная Z-матрица последовательных R+L на портах."""
    w = _omega(freq_hz)
    n = len(freq_hz)
    z = np.zeros((n, 2, 2), dtype=complex)
    z[:, 0, 0] = r1 + 1j * w * l1_h
    z[:, 1, 1] = r2 + 1j * w * l2_h
    return z


def y_intrinsic_cold_fet(freq_hz: np.ndarray, intrinsic: IntrinsicColdFET) -> np.ndarray:
    """Y-матрица π-эквивалента cold-FET (Cgs, Cgd, Cds) с опциональным Lg_int."""
    w = _omega(freq_hz)
    n = len(freq_hz)
    cgs, cgd, cds = intrinsic.cgs_f, intrinsic.cgd_f, intrinsic.cds_f
    y = np.zeros((n, 2, 2), dtype=complex)
    y[:, 0, 0] = 1j * w * (cgs + cgd)
    y[:, 1, 1] = 1j * w * (cgd + cds)
    y[:, 0, 1] = -1j * w * cgd
    y[:, 1, 0] = y[:, 0, 1]
    if intrinsic.lg_int_h > 0:
        z = _inv2x2(y)
        z[:, 0, 0] = z[:, 0, 0] + 1j * w * intrinsic.lg_int_h
        y = _inv2x2(z)
    return y


def _inv2x2(m: np.ndarray) -> np.ndarray:
    """Побочно-диагональное обращение 2×2 по частотам."""
    a = m[:, 0, 0]
    b = m[:, 0, 1]
    c = m[:, 1, 0]
    d = m[:, 1, 1]
    det = a * d - b * c
    out = np.zeros_like(m)
    out[:, 0, 0] = d / det
    out[:, 0, 1] = -b / det
    out[:, 1, 0] = -c / det
    out[:, 1, 1] = a / det
    return out


def compose_measured_y(
    y_intrinsic: np.ndarray,
    y_open: np.ndarray,
    z_series: np.ndarray,
) -> np.ndarray:
    """
    Прямая модель измерения: Y_meas = Y_open + (Z_s + Y_int^{-1})^{-1}.

    Согласована с формулой open-short деэмбеддинга.
    """
    y_int_inv = _inv2x2(y_intrinsic)
    z_sum = z_series + y_int_inv
    y_core = _inv2x2(z_sum)
    return y_open + y_core


def matched_thru_s(freq_hz: np.ndarray, s11: float = 0.02, s21: float = 0.98) -> np.ndarray:
    """S-матрица согласованной thru/load-линии (низкий |S11| для OSL)."""
    n = len(freq_hz)
    s = np.zeros((n, 2, 2), dtype=complex)
    s[:, 0, 0] = s11
    s[:, 1, 1] = s11
    s[:, 0, 1] = s21
    s[:, 1, 0] = s21
    return s


def _z_forward_intrinsic(
    freq_hz: np.ndarray,
    rs: float,
    rch: float,
    bias: ForwardColdFETBias,
) -> np.ndarray:
    """
    Z-матрица forward-bias intrinsic части (без pad/leg паразитов).

    Включает диодное η·V_t/Ig в Z11 и Z22, и распределение Rch 1/3, 1/2.
    На высоких частотах добавляется ёмкость диода Cdiode (если задана).
    """
    n = len(freq_hz)
    w = _omega(freq_hz)
    z = np.zeros((n, 2, 2), dtype=complex)

    k_b = 1.380649e-23
    q = 1.602176634e-19
    v_t = k_b * bias.temperature_k / q
    diode_r = bias.eta * v_t / max(bias.ig_a, 1e-12)

    z[:, 0, 0] = rs + rch / 3.0 + diode_r
    z[:, 1, 1] = rs + rch + diode_r  # тут Rd appears at port-level, добавим снаружи
    z[:, 0, 1] = rs + rch / 2.0
    z[:, 1, 0] = z[:, 0, 1]

    # Высокочастотный сброс через ёмкость диода: Z_diode = (1 + jω·Cd·Rdiode)^{-1} · Rdiode
    if bias.cdiode_f > 0:
        z_d = diode_r / (1.0 + 1j * w * bias.cdiode_f * diode_r)
        z[:, 0, 0] = rs + rch / 3.0 + z_d
        z[:, 1, 1] = rs + rch + z_d
    return z


def build_forward_cold_fet_set(
    frequency_hz: np.ndarray | None = None,
    pad: PadParasitics | None = None,
    bias: ForwardColdFETBias | None = None,
    z0: float = 50.0,
) -> SyntheticForwardColdFETSet:
    """
    Сгенерировать forward-bias cold-FET S-параметры с известными Rs, Rg, Rd, Rch.

    Прямая модель::

        Z_meas = diag([Rg + jωLg, Rd + jωLd]) + Z_intrinsic_forward

    где Z_intrinsic_forward строится по теории Dambrine.

    Args:
        frequency_hz: Частоты, Гц. По умолчанию 0.5–40 ГГц, 201 точка.
        pad: PadParasitics с rg_ohm, rd_ohm, lg_h, ld_h (Rs здесь = bias.rs_int_ohm).
        bias: ForwardColdFETBias с rs_int_ohm, rch_ohm, eta, ig_a.
        z0: Опорное сопротивление, Ом.

    Returns:
        SyntheticForwardColdFETSet — содержит rf.Network для round-trip тестов.
    """
    if frequency_hz is None:
        frequency_hz = np.linspace(0.5e9, 40e9, 201)
    if pad is None:
        pad = PadParasitics()
    if bias is None:
        bias = ForwardColdFETBias()

    n = len(frequency_hz)
    w = _omega(frequency_hz)

    z_int = _z_forward_intrinsic(frequency_hz, bias.rs_int_ohm, bias.rch_ohm, bias)
    z_meas = z_int.copy()
    # На каждый порт добавляем Rg+jωLg / Rd+jωLd (Rs внутри z_int)
    z_meas[:, 0, 0] += pad.rg_ohm + 1j * w * pad.lg_h
    z_meas[:, 1, 1] += pad.rd_ohm + 1j * w * pad.ld_h

    # Pad shunt (открытая структура добавляется параллельно через y)
    y_meas = _z_to_y(z_meas)
    y_meas += y_shunt_from_caps(frequency_hz, pad.cpg_f, pad.cpd_f, pad.cpgd_f)

    freq = rf.Frequency.from_f(frequency_hz, unit="Hz")
    return SyntheticForwardColdFETSet(
        frequency=freq,
        forward_net=network_from_y(frequency_hz, y_meas, z0=z0),
        z_forward=_y_to_z_3d(y_meas),
        bias=bias,
        pad=pad,
        true_rs_ohm=bias.rs_int_ohm,
        true_rg_ohm=pad.rg_ohm,
        true_rd_ohm=pad.rd_ohm,
        true_rch_ohm=bias.rch_ohm,
    )


def build_forward_cold_fet_current_sweep(
    ig_list_a: list[float],
    frequency_hz: np.ndarray | None = None,
    pad: PadParasitics | None = None,
    bias_template: ForwardColdFETBias | None = None,
    z0: float = 50.0,
) -> tuple[list[SyntheticForwardColdFETSet], list[float]]:
    """
    Свип forward-bias измерений по току затвора для двухточечной Dambrine.

    Args:
        ig_list_a: Список значений Ig (≥2), А.
        frequency_hz: Частоты, Гц.
        pad: Паразиты площадок.
        bias_template: Шаблон bias; ig_a будет заменяться значениями из ig_list_a.
        z0: Опорное сопротивление.

    Returns:
        (Список SyntheticForwardColdFETSet, список Ig).
    """
    if bias_template is None:
        bias_template = ForwardColdFETBias()
    sets: list[SyntheticForwardColdFETSet] = []
    for ig in ig_list_a:
        bias = ForwardColdFETBias(
            rs_int_ohm=bias_template.rs_int_ohm,
            rch_ohm=bias_template.rch_ohm,
            eta=bias_template.eta,
            ig_a=ig,
            temperature_k=bias_template.temperature_k,
            cdiode_f=bias_template.cdiode_f,
        )
        sets.append(build_forward_cold_fet_set(frequency_hz, pad, bias, z0))
    return sets, list(ig_list_a)


def _z_to_y(z: np.ndarray) -> np.ndarray:
    return _inv2x2(z)


def _y_to_z_3d(y: np.ndarray) -> np.ndarray:
    return _inv2x2(y)


def build_synthetic_deembed_set(
    frequency_hz: np.ndarray | None = None,
    pad: PadParasitics | None = None,
    intrinsic: IntrinsicColdFET | None = None,
    z0: float = 50.0,
) -> SyntheticDeembedSet:
    """
    Создать согласованный набор open / short / cold_fet S-параметров.

    Args:
        frequency_hz: Частоты, Гц. По умолчанию 0.5–40 ГГц, 201 точка.
        pad: Паразиты площадок.
        intrinsic: Внутренние ёмкости cold-FET.
        z0: Опорное сопротивление, Ом.

    Returns:
        SyntheticDeembedSet с сетями scikit-rf.
    """
    if frequency_hz is None:
        frequency_hz = np.linspace(0.5e9, 40e9, 201)
    if pad is None:
        pad = PadParasitics()
    if intrinsic is None:
        intrinsic = IntrinsicColdFET()

    y_open = y_shunt_from_caps(frequency_hz, pad.cpg_f, pad.cpd_f, pad.cpgd_f)
    z_series = z_series_from_rl(
        frequency_hz, pad.rg_ohm, pad.rd_ohm, pad.lg_h, pad.ld_h
    )
    y_int = y_intrinsic_cold_fet(frequency_hz, intrinsic)

    # Open: только шунт
    y_short = y_open + _inv2x2(z_series)
    # Cold-FET: шунт + последовательные паразиты + intrinsic
    y_cold = compose_measured_y(y_int, y_open, z_series)

    freq = rf.Frequency.from_f(frequency_hz, unit="Hz")
    return SyntheticDeembedSet(
        frequency=freq,
        open_net=network_from_y(frequency_hz, y_open, z0=z0),
        short_net=network_from_y(frequency_hz, y_short, z0=z0),
        cold_fet_net=network_from_y(frequency_hz, y_cold, z0=z0),
        load_net=network_from_s(frequency_hz, matched_thru_s(frequency_hz), z0=z0),
        intrinsic_y=y_int,
        pad_y_open=y_open,
        series_z=z_series,
    )
