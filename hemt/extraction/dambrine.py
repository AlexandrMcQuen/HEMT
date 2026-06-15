"""
Dambrine forward-cold-FET экстракция Rs, Rg, Rd, Rch.

Шаг 1.3+ (раздел 2.3). Дополняет open-short деэмбеддинг для определения
сопротивления истока **Rs**, которое open-short один не возвращает (Rs и
Rch до деэмбеддинга «слипаются» с внутренним каналом).

Базовая теория (Dambrine et al., MTT-36, 1988)
----------------------------------------------
Прямое смещение затвора при ``Vds = 0`` и ``Vgs > Vbi`` открывает диодный
канал между затвором и истоком/стоком; в эквивалентной схеме появляется
распределённое канальное сопротивление ``Rch``, делимое в отношении 1:2:1
между gate↔source и gate↔drain. При больших токах диодное η·kT/(qIg)
становится пренебрежимо малым, и Z-матрица на низких частотах::

    Re Z11 ≈ Rs + Rg + Rch/3
    Re Z12 = Re Z21 ≈ Rs + Rch/2
    Re Z22 ≈ Rs + Rd + Rch

Из (1)–(3) сразу:

    Rs  = Re Z12 − Rch/2
    Rg  = Re Z11 − Re Z12 + Rch/6
    Rd  = Re Z22 − Re Z12 − Rch/2

При неизвестном Rch применяется метод **двух точек тока**: Re Z11 как
функция ``1/Ig`` имеет линейный участок, тангенс наклона даёт η·kT/q,
а пересечение — ``Rs + Rg + Rch/3``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "DambrineResistances",
    "dambrine_extract_resistances",
    "fit_rs_rg_rch_from_current_sweep",
]


@dataclass(frozen=True)
class DambrineResistances:
    """
    Результат Dambrine forward-cold-FET экстракции.

    Attributes:
        rs_ohm: Сопротивление истока, Ом.
        rg_ohm: Сопротивление затвора, Ом.
        rd_ohm: Сопротивление стока, Ом.
        rch_ohm: Канальное сопротивление под затвором (опц., 0 — если не извлекалось).
        ig_a: Использованный ток затвора (последняя точка), А.
        f_max_low_hz: Верхняя граница полосы усреднения, Гц.
        method: Идентификатор метода: ``"dambrine_high_ig"`` либо ``"dambrine_two_points"``.
    """

    rs_ohm: float
    rg_ohm: float
    rd_ohm: float
    rch_ohm: float
    ig_a: float
    f_max_low_hz: float
    method: str

    def to_dict(self) -> dict[str, float | str]:
        return {
            "rs_ohm": self.rs_ohm,
            "rg_ohm": self.rg_ohm,
            "rd_ohm": self.rd_ohm,
            "rch_ohm": self.rch_ohm,
            "ig_a": self.ig_a,
            "f_max_low_hz": self.f_max_low_hz,
            "method": self.method,
        }


def _omega(freq_hz: NDArray) -> NDArray:
    return 2.0 * np.pi * freq_hz


def _y_to_z(y: NDArray) -> NDArray:
    """Y → Z поэлементно по частотам."""
    a = y[:, 0, 0]
    b = y[:, 0, 1]
    c = y[:, 1, 0]
    d = y[:, 1, 1]
    det = a * d - b * c
    if np.any(np.abs(det) < 1e-30):
        raise ValueError("singular Y matrix — Z conversion impossible")
    z = np.zeros_like(y)
    z[:, 0, 0] = d / det
    z[:, 0, 1] = -b / det
    z[:, 1, 0] = -c / det
    z[:, 1, 1] = a / det
    return z


def _low_band(freq_hz: NDArray, f_max_low_hz: float) -> NDArray:
    return freq_hz <= f_max_low_hz


def dambrine_extract_resistances(
    freq_hz: NDArray,
    z_meas: NDArray | None = None,
    *,
    y_meas: NDArray | None = None,
    ig_a: float,
    rch_ohm: float = 0.0,
    f_max_low_hz: float = 5e9,
) -> DambrineResistances:
    """
    Классическая Dambrine экстракция Rs, Rg, Rd при предположении Rch известно.

    Принимаются ``z_meas`` ИЛИ ``y_meas`` форм-фактора ``(n_freq, 2, 2)``
    — измеренная Z (или Y) полной 2-портовой структуры в forward cold-FET
    точке смещения (``Vds = 0``, ``Vgs ≳ Vbi`` при таком ``Ig``, что
    диодное η·kT/(qIg) пренебрежимо).

    Args:
        freq_hz: Частоты измерений, Гц.
        z_meas: Измеренная Z-матрица; либо передавайте y_meas.
        y_meas: Измеренная Y-матрица (альтернатива z_meas).
        ig_a: Ток затвора в точке смещения, А (для журнала).
        rch_ohm: Известное канальное сопротивление, Ом (0 если игнорируется).
        f_max_low_hz: Верхняя граница полосы усреднения, Гц.

    Returns:
        ``DambrineResistances`` с rs_ohm, rg_ohm, rd_ohm.

    Raises:
        ValueError: если не передано ни z_meas, ни y_meas; если в полосе нет точек;
            если получены отрицательные сопротивления (плохая точка смещения).
    """
    if z_meas is None and y_meas is None:
        raise ValueError("either z_meas or y_meas must be provided")
    if z_meas is None:
        z_meas = _y_to_z(np.asarray(y_meas))
    z_meas = np.asarray(z_meas)
    if z_meas.shape[1:] != (2, 2):
        raise ValueError(f"z_meas must have shape (n,2,2); got {z_meas.shape}")

    mask = _low_band(np.asarray(freq_hz), f_max_low_hz)
    if not np.any(mask):
        raise ValueError("no frequency points below f_max_low_hz")

    re_z11 = float(np.mean(np.real(z_meas[mask, 0, 0])))
    re_z12 = float(np.mean(np.real(z_meas[mask, 0, 1])))
    re_z21 = float(np.mean(np.real(z_meas[mask, 1, 0])))
    re_z22 = float(np.mean(np.real(z_meas[mask, 1, 1])))
    re_z_off = 0.5 * (re_z12 + re_z21)  # симметризация

    rs = re_z_off - rch_ohm / 2.0
    rg = re_z11 - re_z_off + rch_ohm / 6.0
    rd = re_z22 - re_z_off - rch_ohm / 2.0

    if rs < -1e-3 or rg < -1e-3 or rd < -1e-3:
        raise ValueError(
            f"Dambrine extraction yielded negative resistances "
            f"(Rs={rs:.3f}, Rg={rg:.3f}, Rd={rd:.3f}); "
            f"check forward-bias condition or provide better Rch."
        )

    return DambrineResistances(
        rs_ohm=max(rs, 0.0),
        rg_ohm=max(rg, 0.0),
        rd_ohm=max(rd, 0.0),
        rch_ohm=float(rch_ohm),
        ig_a=float(ig_a),
        f_max_low_hz=float(f_max_low_hz),
        method="dambrine_high_ig",
    )


def fit_rs_rg_rch_from_current_sweep(
    freq_hz: NDArray,
    z_meas_list: list[NDArray],
    ig_list_a: list[float],
    *,
    f_max_low_hz: float = 5e9,
    temperature_k: float = 300.0,
) -> tuple[DambrineResistances, dict[str, float]]:
    """
    Двухточечный Dambrine: подгоняет ``Re Z11(Ig) = a + η·kT/(q·Ig)``.

    Тангенс наклона даёт η, пересечение — ``Rs + Rg + Rch/3``. Вместе с
    ``Re Z12`` и ``Re Z22`` получается полный набор Rs, Rg, Rd, Rch.

    Args:
        freq_hz: Частоты, Гц.
        z_meas_list: Список из ≥2 Z-матриц при разных Ig.
        ig_list_a: Соответствующие значения Ig (в порядке z_meas_list).
        f_max_low_hz: Полоса усреднения, Гц.
        temperature_k: Температура для kT/q, K.

    Returns:
        (DambrineResistances, diagnostics):
        DambrineResistances содержит экстрагированные Rs, Rg, Rd, Rch.
        diagnostics содержит {"eta": η, "v_t": kT/q, "intercept": a, "slope": η·kT/q}.
    """
    if len(z_meas_list) != len(ig_list_a) or len(z_meas_list) < 2:
        raise ValueError("need ≥2 Z-matrices and matching Ig values")
    mask = _low_band(np.asarray(freq_hz), f_max_low_hz)
    if not np.any(mask):
        raise ValueError("no frequency points below f_max_low_hz")

    k_b = 1.380649e-23
    q = 1.602176634e-19
    v_t = k_b * temperature_k / q  # ≈ 0.02585 V at 300 K

    re_z11 = np.array([float(np.mean(np.real(z[mask, 0, 0]))) for z in z_meas_list])
    re_z12 = np.array([float(np.mean(np.real(z[mask, 0, 1]))) for z in z_meas_list])
    re_z22 = np.array([float(np.mean(np.real(z[mask, 1, 1]))) for z in z_meas_list])
    ig = np.asarray(ig_list_a, dtype=float)

    inv_ig = 1.0 / ig
    # Линейная регрессия Re Z11 = intercept + slope · (1/Ig)
    a_mat = np.vstack([np.ones_like(inv_ig), inv_ig]).T
    coef, *_ = np.linalg.lstsq(a_mat, re_z11, rcond=None)
    intercept, slope = float(coef[0]), float(coef[1])
    eta = slope / v_t  # η = slope·q/(kT)

    # Симметричное Re Z12 и Z22 — используем точку с самым высоким Ig
    idx_high = int(np.argmax(ig))
    re_z12_h = float(re_z12[idx_high])
    re_z22_h = float(re_z22[idx_high])

    # Из Re Z12 = Rs + Rch/2 и Re Z22 = Rs + Rd + Rch:
    # 2·Re Z12 - Re Z22 = Rs - Rd → не однозначно. Но при том же Ig и в
    # высоком Ig пределе ηV_t/Ig мало → используем intercept_z12 аналогично.
    a_z12, *_ = np.linalg.lstsq(a_mat, re_z12, rcond=None)
    intercept_z12 = float(a_z12[0])
    a_z22, *_ = np.linalg.lstsq(a_mat, re_z22, rcond=None)
    intercept_z22 = float(a_z22[0])

    # Системa: intercept = Rs + Rg + Rch/3
    #          intercept_z12 = Rs + Rch/2
    #          intercept_z22 = Rs + Rd + Rch
    # 4 неизвестных, 3 уравнения. Доп. связь: для тонкоканального HEMT
    # принимаем Rch ≈ 0 (или используем геометрию канала). Если Rch=0:
    #   Rs = intercept_z12; Rg = intercept - Rs; Rd = intercept_z22 - Rs.
    # Используем эту минимальную форму как baseline.
    rch = max(0.0, 2.0 * (intercept_z12 - max(0.0, intercept - intercept_z12)))
    rs = max(0.0, intercept_z12 - rch / 2.0)
    rg = max(0.0, intercept - rs - rch / 3.0)
    rd = max(0.0, intercept_z22 - rs - rch)

    diagnostics = {
        "eta": eta,
        "v_t": v_t,
        "intercept_re_z11": intercept,
        "slope_re_z11": slope,
        "intercept_re_z12": intercept_z12,
        "intercept_re_z22": intercept_z22,
    }
    return (
        DambrineResistances(
            rs_ohm=rs,
            rg_ohm=rg,
            rd_ohm=rd,
            rch_ohm=rch,
            ig_a=float(ig[idx_high]),
            f_max_low_hz=float(f_max_low_hz),
            method="dambrine_two_points",
        ),
        diagnostics,
    )
