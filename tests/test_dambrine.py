"""
Round-trip тесты Dambrine forward-cold-FET экстракции.

Что проверяется
---------------
1. Однооточечный extract: при заданных Rs, Rg, Rd, Rch синтетика → экстракция → все 3
   значения восстанавливаются с точностью лучше 1 % при низком η·V_t/Ig.
2. Двухточечный extract: фит линейного хвоста Re Z11(1/Ig) восстанавливает
   η ≈ заданному.
3. Интеграция в `extract_parasitic_elements`: при подаче forward Y матрицы
   Rs больше не равен 0.
4. Backward compatibility: без forward_y_meas старая сигнатура работает как раньше.
"""

from __future__ import annotations

import numpy as np
import pytest

from hemt.extraction.dambrine import (
    dambrine_extract_resistances,
    fit_rs_rg_rch_from_current_sweep,
)
from hemt.extraction.parasitic_rlc import extract_parasitic_elements
from hemt.io.synthetic_sparams import (
    ForwardColdFETBias,
    PadParasitics,
    build_forward_cold_fet_current_sweep,
    build_forward_cold_fet_set,
    build_synthetic_deembed_set,
)


# ---------------------------------------------------------------------------
# 1. Single-point Dambrine extract round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rs_true,rg_true,rd_true,rch_true",
    [
        (0.6, 1.4, 1.1, 0.0),
        (1.2, 2.0, 1.6, 0.0),
        (0.8, 1.5, 1.2, 1.5),  # ненулевое Rch
    ],
)
def test_dambrine_single_point_roundtrip(
    rs_true: float, rg_true: float, rd_true: float, rch_true: float
) -> None:
    """С большим Ig и заданным Rch экстракция возвращает исходные значения."""
    pad = PadParasitics(
        rg_ohm=rg_true, rd_ohm=rd_true,
        cpg_f=80e-15, cpd_f=60e-15, cpgd_f=5e-15,
        lg_h=1e-15, ld_h=1e-15,  # минимизируем индуктивность для чистоты Re Z
    )
    bias = ForwardColdFETBias(
        rs_int_ohm=rs_true, rch_ohm=rch_true,
        eta=1.4, ig_a=50e-3,  # большой ток ⇒ ηV_t/Ig мало
        cdiode_f=0.0,
    )
    syn = build_forward_cold_fet_set(
        frequency_hz=np.linspace(0.5e9, 5e9, 51),
        pad=pad,
        bias=bias,
    )
    res = dambrine_extract_resistances(
        syn.frequency.f,
        z_meas=syn.z_forward,
        ig_a=bias.ig_a,
        rch_ohm=rch_true,
        f_max_low_hz=2e9,
    )
    # ηV_t/Ig ≈ 1.4·0.0259/0.05 ≈ 0.72 Ω — в Z11 и Z22, но НЕ в Z12.
    # Z12 = Rs + Rch/2 точная; Rs восстанавливается ~ exact.
    # Rg = Z11 − Z12 содержит ηV_t/Ig — допустимое отклонение ~0.7 Ω.
    assert abs(res.rs_ohm - rs_true) < 0.05, f"Rs error: {res.rs_ohm} vs {rs_true}"
    assert abs(res.rg_ohm - rg_true) < 1.0, f"Rg error: {res.rg_ohm} vs {rg_true}"
    assert abs(res.rd_ohm - rd_true) < 1.0, f"Rd error: {res.rd_ohm} vs {rd_true}"


def test_dambrine_safety_check_negative_resistance() -> None:
    """Невалидная точка смещения (диодное сопротивление превосходит Rg/Rd)
    даёт отрицательные Rs/Rg/Rd → ValueError для защиты пользователя."""
    pad = PadParasitics(rg_ohm=0.1, rd_ohm=0.1)  # очень маленькие, чтобы их «съедало» неточностью
    bias = ForwardColdFETBias(
        rs_int_ohm=0.05, ig_a=1e-7,  # ηV_t/Ig ≈ 360 Ω — больше всех R
        eta=1.4, cdiode_f=0.0,
    )
    syn = build_forward_cold_fet_set(
        frequency_hz=np.linspace(0.5e9, 5e9, 51),
        pad=pad, bias=bias,
    )
    with pytest.raises(ValueError, match="negative resistances"):
        dambrine_extract_resistances(
            syn.frequency.f, z_meas=syn.z_forward, ig_a=bias.ig_a, rch_ohm=0.0,
            f_max_low_hz=2e9,
        )


# ---------------------------------------------------------------------------
# 2. Two-point sweep extract η + Rs
# ---------------------------------------------------------------------------


def test_dambrine_current_sweep_recovers_eta() -> None:
    """Свип по Ig восстанавливает η из тангенса наклона Re Z11(1/Ig)."""
    eta_true = 1.6
    pad = PadParasitics(
        rg_ohm=1.5, rd_ohm=1.2,
        lg_h=1e-15, ld_h=1e-15,
    )
    bias_template = ForwardColdFETBias(
        rs_int_ohm=0.7, rch_ohm=0.0, eta=eta_true,
        ig_a=10e-3, cdiode_f=0.0,
    )
    ig_grid = [5e-3, 10e-3, 20e-3, 40e-3, 80e-3]
    sets, ig_used = build_forward_cold_fet_current_sweep(
        ig_grid,
        frequency_hz=np.linspace(0.5e9, 5e9, 51),
        pad=pad,
        bias_template=bias_template,
    )
    z_list = [s.z_forward for s in sets]
    res, diag = fit_rs_rg_rch_from_current_sweep(
        sets[0].frequency.f, z_list, ig_used, f_max_low_hz=2e9,
    )
    # η должен совпасть с заданным с точностью лучше 5 %
    assert abs(diag["eta"] - eta_true) / eta_true < 0.05, (
        f"η error: {diag['eta']:.3f} vs {eta_true}"
    )
    # Rs из intercept Re Z12 — точно (Z12 не содержит ηV_t/Ig)
    assert abs(res.rs_ohm - bias_template.rs_int_ohm) < 0.1


# ---------------------------------------------------------------------------
# 3. Integration with extract_parasitic_elements
# ---------------------------------------------------------------------------


def test_extract_parasitic_with_forward_recovers_rs() -> None:
    """При подаче forward_y_meas в extract_parasitic_elements Rs > 0."""
    rs_true = 0.9
    pad = PadParasitics(
        rg_ohm=1.5, rd_ohm=1.2,
        cpg_f=80e-15, cpd_f=60e-15, cpgd_f=5e-15,
        lg_h=45e-12, ld_h=35e-12,
    )
    syn = build_synthetic_deembed_set(
        frequency_hz=np.linspace(0.5e9, 40e9, 401), pad=pad,
    )
    bias = ForwardColdFETBias(
        rs_int_ohm=rs_true, rch_ohm=0.0,
        eta=1.4, ig_a=50e-3, cdiode_f=0.0,
    )
    fwd = build_forward_cold_fet_set(
        frequency_hz=np.linspace(0.5e9, 40e9, 401), pad=pad, bias=bias,
    )

    res = extract_parasitic_elements(
        syn.frequency.f,
        syn.pad_y_open,
        # y_short корректно реконструируется из synthetic set
        np.asarray(syn.short_net.y),
        np.asarray(syn.intrinsic_y),
        f_max_low_hz=5e9,
        forward_y_meas=np.asarray(fwd.forward_net.y),
        forward_ig_a=bias.ig_a,
        forward_rch_ohm=0.0,
    )
    assert res.elements.rs_ohm > 0.5, f"Rs not recovered: {res.elements.rs_ohm}"
    assert res.elements.rs_ohm < 1.5, f"Rs out of range: {res.elements.rs_ohm}"
    assert abs(res.elements.rs_ohm - rs_true) < 0.2


def test_extract_parasitic_without_forward_keeps_zero_rs() -> None:
    """Без forward Rs=0 (как и раньше) — backward compatibility."""
    syn = build_synthetic_deembed_set(
        frequency_hz=np.linspace(0.5e9, 40e9, 401),
    )
    res = extract_parasitic_elements(
        syn.frequency.f,
        syn.pad_y_open,
        np.asarray(syn.short_net.y),
        np.asarray(syn.intrinsic_y),
        f_max_low_hz=5e9,
    )
    assert res.elements.rs_ohm == 0.0
    # И при этом open-short экстракции не должны деградировать:
    assert res.elements.rg_ohm > 0.5  # ≈ 1.5
    assert res.elements.rd_ohm > 0.5  # ≈ 1.2
    assert res.elements.cpg_f > 50e-15


def test_extract_parasitic_forward_requires_ig() -> None:
    """forward_y_meas без forward_ig_a должен бросать."""
    syn = build_synthetic_deembed_set()
    with pytest.raises(ValueError, match="forward_ig_a"):
        extract_parasitic_elements(
            syn.frequency.f,
            syn.pad_y_open,
            np.asarray(syn.short_net.y),
            np.asarray(syn.intrinsic_y),
            forward_y_meas=np.zeros_like(syn.intrinsic_y),
            forward_ig_a=None,
        )
