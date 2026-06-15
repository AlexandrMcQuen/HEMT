"""
Экстракция паразитных Rs, Rd, Rg, Cpg, Cpd и индуктивностей затвора.

Шаг 1.3 (раздел 2.3).

После open-short деэмбеддинга (шаг 1.2):
    Z_series = (Y_short - Y_open)^{-1}  — последовательные R, L
    Y_open   — шунтовые Cpg, Cpd

Научная новизна №1:
    split_gate_inductance — разделение Lg_int / Lg_ext по резонансу |Z_in(f)|
    на холодном деэмбеддированном отклике.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import skrf as rf

from hemt.core.equivalent_circuit import ParasiticElements
from hemt.extraction.dambrine import (
    DambrineResistances,
    dambrine_extract_resistances,
)
from hemt.extraction.deembedding import align_networks, intrinsic_y_open_short

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "ParasiticExtractionResult",
    "z_series_from_open_short",
    "extract_pad_capacitances",
    "extract_contact_resistances",
    "extract_series_inductances",
    "split_gate_inductance",
    "extract_parasitic_elements",
    "extract_parasitic_from_networks",
]


@dataclass
class ParasiticExtractionResult:
    """Результат экстракции паразитных элементов."""

    elements: ParasiticElements
    z_series: NDArray
    y_open: NDArray
    y_intrinsic: NDArray
    frequency_hz: NDArray


def _inv2x2(m: NDArray) -> NDArray:
    a, b = m[:, 0, 0], m[:, 0, 1]
    c, d = m[:, 1, 0], m[:, 1, 1]
    det = a * d - b * c
    if np.any(np.abs(det) < 1e-30):
        raise ValueError("singular 2x2 matrix in parasitic extraction")
    out = np.zeros_like(m)
    out[:, 0, 0] = d / det
    out[:, 0, 1] = -b / det
    out[:, 1, 0] = -c / det
    out[:, 1, 1] = a / det
    return out


def _low_freq_mask(freq_hz: NDArray, f_max_hz: float) -> NDArray:
    return freq_hz <= f_max_hz


def _omega(freq_hz: NDArray) -> NDArray:
    return 2.0 * np.pi * freq_hz


def z_series_from_open_short(y_open: NDArray, y_short: NDArray) -> NDArray:
    """
    Последовательная Z-матрица паразитов из open и short.

    Args:
        y_open: Y-матрица open-структуры, (n_freq, 2, 2).
        y_short: Y-матрица short-структуры.

    Returns:
        Z_series = (Y_short - Y_open)^{-1}.
    """
    if y_open.shape != y_short.shape:
        raise ValueError("Y-matrix shapes must match")
    return _inv2x2(y_short - y_open)


def extract_pad_capacitances(
    freq_hz: NDArray,
    y_open: NDArray,
    f_max_low_hz: float = 5e9,
) -> tuple[float, float, float]:
    """
    Извлечь Cpg, Cpd, Cpgd из open-структуры на низких частотах.

    C_ij ≈ Im(Y_ij) / ω.

    Args:
        freq_hz: Частоты, Гц.
        y_open: Y open-структуры.
        f_max_low_hz: Верхняя граница «низкочастотной» полосы.

    Returns:
        (cpg_f, cpd_f, cpgd_f) в фарадах.
    """
    mask = _low_freq_mask(freq_hz, f_max_low_hz)
    if not np.any(mask):
        raise ValueError("no frequency points below f_max_low_hz")
    w = _omega(freq_hz[mask])
    cpg = float(np.mean(np.imag(y_open[mask, 0, 0]) / w))
    cpd = float(np.mean(np.imag(y_open[mask, 1, 1]) / w))
    cpgd = float(np.mean(np.imag(y_open[mask, 0, 1]) / w))
    return cpg, cpd, cpgd


def extract_contact_resistances(
    freq_hz: NDArray,
    z_series: NDArray,
    f_max_low_hz: float = 5e9,
) -> tuple[float, float]:
    """
    Извлечь Rg и Rd из диагонали Z_series на низких частотах.

    Args:
        freq_hz: Частоты, Гц.
        z_series: Последовательная Z-матрица.
        f_max_low_hz: Верхняя граница усреднения.

    Returns:
        (rg_ohm, rd_ohm).
    """
    mask = _low_freq_mask(freq_hz, f_max_low_hz)
    if not np.any(mask):
        raise ValueError("no frequency points below f_max_low_hz")
    rg = float(np.mean(np.real(z_series[mask, 0, 0])))
    rd = float(np.mean(np.real(z_series[mask, 1, 1])))
    return rg, rd


def extract_series_inductances(
    freq_hz: NDArray,
    z_series: NDArray,
    f_max_low_hz: float = 5e9,
) -> tuple[float, float]:
    """
    Извлечь полные индуктивности затвора и стока из Z_series.

    L ≈ Im(Z) / ω на низких частотах.

    Returns:
        (lg_total_h, ld_h).
    """
    mask = _low_freq_mask(freq_hz, f_max_low_hz)
    if not np.any(mask):
        raise ValueError("no frequency points below f_max_low_hz")
    w = _omega(freq_hz[mask])
    lg = float(np.mean(np.imag(z_series[mask, 0, 0]) / w))
    ld = float(np.mean(np.imag(z_series[mask, 1, 1]) / w))
    return max(lg, 0.0), max(ld, 0.0)



def _estimate_l_int_from_intrinsic_z(
    freq_hz: NDArray,
    z_diag: NDArray,
    f_low_hz: float = 1e9,
    f_high_hz: float = 35e9,
) -> float:
    """
    Оценка L_int из двухчастотной модели Z = jωL + 1/(jωC).

    На низкой частоте оценивается C, на высокой — L.
    """
    idx_low = int(np.argmin(np.abs(freq_hz - f_low_hz)))
    idx_high = int(np.argmin(np.abs(freq_hz - f_high_hz)))
    w1 = _omega(np.array([freq_hz[idx_low]]))[0]
    w2 = _omega(np.array([freq_hz[idx_high]]))[0]
    im1 = float(np.imag(z_diag[idx_low]))
    im2 = float(np.imag(z_diag[idx_high]))

    if im1 >= 0:
        return 0.0
    c_eff = -1.0 / (w1 * im1)
    if c_eff <= 0:
        return 0.0
    l_int = (im2 + 1.0 / (w2 * c_eff)) / w2
    return max(0.0, l_int)


def split_gate_inductance(
    freq_hz: NDArray,
    z_series: NDArray,
    y_intrinsic: NDArray,
    *,
    cgs_f: float | None = None,
    f_scan_min_hz: float = 2e9,
    f_scan_max_hz: float = 40e9,
) -> tuple[float, float, float]:
    """
    Разделение Lg_int и Lg_ext по резонансному отклику (научная новизна №1).

    Алгоритм:
        1. Lg_ext — низкочастотная индуктивность из Z_series (линия затвора).
        2. Lg_int — двухчастотная оценка из Z_int,11 = jωL + 1/(jωC).
        3. f_res — частота минимума |Z_in| (резонанс L–C), Z_in = Z_series + Z_int.

    Args:
        freq_hz: Частоты, Гц.
        z_series: Последовательные паразиты из short-open.
        y_intrinsic: Деэмбеддированная Y cold-FET.
        cgs_f: Не используется напрямую; зарезервировано для расширений.
        f_scan_min_hz: Нижняя граница поиска резонанса.
        f_scan_max_hz: Верхняя граница поиска резонанса.

    Returns:
        (lg_int_h, lg_ext_h, f_res_hz).
    """
    _ = cgs_f  # зарезервировано
    lg_ext, _ = extract_series_inductances(freq_hz, z_series)

    y11 = y_intrinsic[:, 0, 0]
    safe_y11 = np.where(np.abs(y11) > 1e-30, y11, 1e-30 + 0j)
    z11_int = 1.0 / safe_y11
    lg_int = _estimate_l_int_from_intrinsic_z(freq_hz, z11_int)

    z_in = z_series[:, 0, 0] + z11_int
    scan = (freq_hz >= f_scan_min_hz) & (freq_hz <= f_scan_max_hz)
    scan_idx = np.where(scan)[0]
    if len(scan_idx) < 3:
        raise ValueError("need at least 3 points in resonance scan band")
    interior = scan_idx[1:-1]
    local = int(interior[np.argmin(np.abs(z_in[interior]))])
    f_res = float(freq_hz[local])

    return lg_int, lg_ext, f_res


def extract_parasitic_elements(
    freq_hz: NDArray,
    y_open: NDArray,
    y_short: NDArray,
    y_intrinsic_cold: NDArray,
    *,
    f_max_low_hz: float = 5e9,
    f_scan_min_hz: float = 2e9,
    f_scan_max_hz: float = 40e9,
    forward_y_meas: NDArray | None = None,
    forward_ig_a: float | None = None,
    forward_rch_ohm: float = 0.0,
) -> ParasiticExtractionResult:
    """
    Полная экстракция паразитных элементов из Y-матриц.

    Args:
        freq_hz: Частоты, Гц.
        y_open: Y open-структуры.
        y_short: Y short-структуры.
        y_intrinsic_cold: Деэмбеддированная Y cold-FET.
        f_max_low_hz: Полоса для R, L, C на низких частотах.
        f_scan_min_hz: Нижняя граница поиска резонанса Lg.
        f_scan_max_hz: Верхняя граница поиска резонанса Lg.
        forward_y_meas: Опц. Y-матрица forward-bias cold-FET (Vds=0, Vgs>Vbi)
            для Dambrine extraction Rs. Если None, Rs остаётся 0.
        forward_ig_a: Соответствующий Ig в forward-bias точке (для журнала).
        forward_rch_ohm: Известное Rch (Ом); 0 — игнорировать.

    Returns:
        ParasiticExtractionResult с элементами и промежуточными матрицами.
    """
    z_series = z_series_from_open_short(y_open, y_short)
    cpg, cpd, cpgd = extract_pad_capacitances(freq_hz, y_open, f_max_low_hz)
    rg, rd = extract_contact_resistances(freq_hz, z_series, f_max_low_hz)
    lg_total_meas, ld = extract_series_inductances(freq_hz, z_series, f_max_low_hz)
    lg_int, lg_ext, f_res = split_gate_inductance(
        freq_hz,
        z_series,
        y_intrinsic_cold,
        f_scan_min_hz=f_scan_min_hz,
        f_scan_max_hz=f_scan_max_hz,
    )

    rs = 0.0
    if forward_y_meas is not None:
        if forward_ig_a is None:
            raise ValueError("forward_ig_a is required when forward_y_meas is provided")
        # Dambrine forward-bias: возвращает Rs, Rg, Rd.
        # Rg/Rd через forward могут быть точнее, чем через open-short — используем как
        # предпочтительный источник, если результат физически разумен.
        dambrine = dambrine_extract_resistances(
            freq_hz,
            y_meas=forward_y_meas,
            ig_a=forward_ig_a,
            rch_ohm=forward_rch_ohm,
            f_max_low_hz=f_max_low_hz,
        )
        rs = dambrine.rs_ohm
        # Принимаем Dambrine Rg/Rd только если расхождение с open-short < 50 % —
        # иначе доверяем open-short (forward-bias может содержать diode loops).
        if abs(dambrine.rg_ohm - rg) <= 0.5 * max(rg, 0.1):
            rg = dambrine.rg_ohm
        if abs(dambrine.rd_ohm - rd) <= 0.5 * max(rd, 0.1):
            rd = dambrine.rd_ohm

    elements = ParasiticElements(
        rg_ohm=rg,
        rd_ohm=rd,
        rs_ohm=rs,
        cpg_f=cpg,
        cpd_f=cpd,
        cpgd_f=cpgd,
        lg_total_h=lg_int + lg_ext,
        lg_int_h=lg_int,
        lg_ext_h=lg_ext,
        ld_h=ld,
        f_res_hz=f_res,
    )
    return ParasiticExtractionResult(
        elements=elements,
        z_series=z_series,
        y_open=y_open,
        y_intrinsic=y_intrinsic_cold,
        frequency_hz=freq_hz,
    )


def extract_parasitic_from_networks(
    open_net: rf.Network,
    short_net: rf.Network,
    cold_fet_net: rf.Network,
    *,
    f_max_low_hz: float = 5e9,
    f_scan_min_hz: float = 2e9,
    f_scan_max_hz: float = 40e9,
    forward_cold_fet_net: rf.Network | None = None,
    forward_ig_a: float | None = None,
    forward_rch_ohm: float = 0.0,
) -> ParasiticExtractionResult:
    """
    Экстракция из scikit-rf Network: open, short, cold-FET (до деэмбеддинга).

    Cold-FET деэмбеддируется open-short внутри функции. Опционально принимает
    forward-bias cold-FET для Dambrine-извлечения Rs.

    Args:
        open_net: Open-структура.
        short_net: Short-структура.
        cold_fet_net: Cold-FET (измеренный, с паразитами; reverse/pinch-off bias).
        f_max_low_hz: Низкочастотная полоса для R/L/C.
        f_scan_min_hz: Поиск резонанса Lg — нижняя граница.
        f_scan_max_hz: Поиск резонанса Lg — верхняя граница.
        forward_cold_fet_net: Опц. forward-bias cold-FET для Dambrine Rs.
        forward_ig_a: Соответствующий Ig.
        forward_rch_ohm: Известное канальное сопротивление, Ом.

    Returns:
        ParasiticExtractionResult.
    """
    cold, open_a, short_a = align_networks(cold_fet_net, open_net, short_net)
    freq_hz = cold.frequency.f
    y_open = open_a.y
    y_short = short_a.y
    y_int = intrinsic_y_open_short(cold.y, y_open, y_short)

    forward_y = None
    if forward_cold_fet_net is not None:
        aligned_pair = align_networks(forward_cold_fet_net, cold)
        forward_y = aligned_pair[0].y

    return extract_parasitic_elements(
        freq_hz,
        y_open,
        y_short,
        y_int,
        f_max_low_hz=f_max_low_hz,
        f_scan_min_hz=f_scan_min_hz,
        f_scan_max_hz=f_scan_max_hz,
        forward_y_meas=forward_y,
        forward_ig_a=forward_ig_a,
        forward_rch_ohm=forward_rch_ohm,
    )
