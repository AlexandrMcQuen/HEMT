"""
Тесты Maxwell-симметрии и согласованности зарядовой модели.

Что проверяется
---------------
1. Maxwell-симметрия: ∂Q_g/∂V_d == ∂Q_d/∂V_g на всей сетке смещений.
2. Аналитические производные совпадают с численными (центральная разность).
3. Численная смешанная производная коэнергии совпадает с аналитической Cgd.
4. Charge conservation: Q_g + Q_d + Q_s = 0.
5. Физическая монотонность Cgd: уменьшается с ростом Vds в активной области.
6. Cold-FET предел: при Vgs ≪ Vth матрица сходится к линейной (Cgs0, Cgd0, Cds0).
"""

from __future__ import annotations

import numpy as np
import pytest

from hemt.model.charges import (
    ChargeModel,
    ChargeParams,
    default_gan_4x25_charge,
)


# Сетка смещений: subthreshold + linear + saturation
BIAS_GRID = [
    (-3.5, 0.0),    # глубокий cold-FET
    (-3.0, 0.5),    # около порога, низкий Vds
    (-2.5, 1.0),    # триод
    (-1.5, 5.0),    # рабочая точка PA driver
    (-0.5, 10.0),   # сильное насыщение
    (0.0, 15.0),    # перегрузка
    (-1.0, 28.0),   # high-voltage режим (CGH40010-like)
]


@pytest.fixture
def model() -> ChargeModel:
    return default_gan_4x25_charge()


@pytest.fixture
def asymmetric_model() -> ChargeModel:
    """Модель с подчёркнутой нелинейностью (k_gd > 0)."""
    return ChargeModel(
        ChargeParams(
            cgs0_f=250e-15,
            cgd0_f=80e-15,
            cds0_f=45e-15,
            vth_v=-2.5,
            k_g=0.35,
            k_d=0.25,
            k_gd=0.40,
        )
    )


# ---------------------------------------------------------------------------
# 1. Аналитическая Maxwell-симметрия (must hold by construction)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("vgs,vds", BIAS_GRID)
def test_maxwell_symmetric_default(model: ChargeModel, vgs: float, vds: float) -> None:
    """Для дефолтной модели разность ∂Qg/∂Vd − ∂Qd/∂Vg = 0 машинно."""
    residual = model.maxwell_residual(vgs, vds)
    assert residual < 1e-30, f"Maxwell broken at ({vgs}, {vds}): residual={residual}"


@pytest.mark.parametrize("vgs,vds", BIAS_GRID)
def test_maxwell_symmetric_asymmetric_params(
    asymmetric_model: ChargeModel, vgs: float, vds: float
) -> None:
    """С усиленной нелинейностью симметрия всё ещё выполняется."""
    residual = asymmetric_model.maxwell_residual(vgs, vds)
    assert residual < 1e-30


def test_maxwell_via_capacitance_matrix(model: ChargeModel) -> None:
    """CapacitanceMatrix.maxwell_residual_f должен быть нулём."""
    for vgs, vds in BIAS_GRID:
        m = model.capacitance_matrix(vgs, vds)
        assert m.maxwell_residual_f < 1e-30


# ---------------------------------------------------------------------------
# 2. Аналитика == численная производная зарядов
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("vgs,vds", BIAS_GRID)
def test_analytical_matches_numerical_derivatives(
    model: ChargeModel, vgs: float, vds: float
) -> None:
    """∂Qi/∂Vj аналитически и численно должны совпадать с ε ~ O(dv²)."""
    d11, d12, d21, d22 = model.derivatives(vgs, vds)

    dv = 1e-3
    n_d11 = (
        float(model.qgs(vgs + dv, vds)) - float(model.qgs(vgs - dv, vds))
    ) / (2 * dv)
    n_d12 = (
        float(model.qgs(vgs, vds + dv)) - float(model.qgs(vgs, vds - dv))
    ) / (2 * dv)
    n_d21 = (
        float(model.qds(vgs + dv, vds)) - float(model.qds(vgs - dv, vds))
    ) / (2 * dv)
    n_d22 = (
        float(model.qds(vgs, vds + dv)) - float(model.qds(vgs, vds - dv))
    ) / (2 * dv)

    # Tolerance: O(dv²) на гладкой функции даёт ~10⁻⁶ относит. при dv=1e-3
    rel_tol = 5e-5
    abs_tol = 1e-19  # пол шума 0.1 aF
    assert abs(d11 - n_d11) <= max(abs_tol, rel_tol * abs(d11))
    assert abs(d12 - n_d12) <= max(abs_tol, rel_tol * abs(d12))
    assert abs(d21 - n_d21) <= max(abs_tol, rel_tol * abs(d21))
    assert abs(d22 - n_d22) <= max(abs_tol, rel_tol * abs(d22))


# ---------------------------------------------------------------------------
# 3. Численная смешанная производная коэнергии == аналитическая
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("vgs,vds", BIAS_GRID)
def test_co_energy_mixed_partial(model: ChargeModel, vgs: float, vds: float) -> None:
    """∂²W/∂Vg∂Vd (численно) совпадает с ∂Q_g/∂Vd (аналитически)."""
    res = model.numerical_mixed_partial_residual(vgs, vds, dv=2e-3)
    # Tolerance: O(dv²)·max|d⁴W/dV⁴| ~ 1e-15 для cgd0=80fF
    assert res < 1e-15, f"co-energy mixed partial residual = {res}"


# ---------------------------------------------------------------------------
# 4. Charge conservation Q_g + Q_d + Q_s = 0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("vgs,vds", BIAS_GRID)
def test_charge_conservation(model: ChargeModel, vgs: float, vds: float) -> None:
    """Узловые заряды должны суммироваться в ноль."""
    qg = float(model.qgs(vgs, vds))
    qd = float(model.qds(vgs, vds))
    qs = float(model.qs(vgs, vds))
    total = qg + qd + qs
    # |total| должно быть машинно нулём, но qs определён как -qg-qd, поэтому это тождество
    assert abs(total) < 1e-25


# ---------------------------------------------------------------------------
# 5. Физика: Cgd падает с Vds в активной области
# ---------------------------------------------------------------------------


def test_cgd_decreases_with_vds_active_region(model: ChargeModel) -> None:
    """В активной точке (Vgs выше Vth) Cgd монотонно падает с Vds."""
    vgs_active = -1.0  # выше Vth=-2.8
    vds_sweep = np.linspace(0.5, 25.0, 30)
    cgd_values = np.array([model.cgd_at(vgs_active, float(v)) for v in vds_sweep])

    # Должно быть монотонное (или почти-монотонное) убывание.
    # Допустим до 5% локальных подъёмов из-за дискретизации:
    diffs = np.diff(cgd_values)
    n_violations = int(np.sum(diffs > 1e-18))
    assert n_violations < 2, (
        f"Cgd not monotonically decreasing: {n_violations} violations "
        f"(values fF: {cgd_values * 1e15})"
    )

    # Полное падение от Vds=0.5 до Vds=25 должно быть значимым (> 10%)
    drop = (cgd_values[0] - cgd_values[-1]) / cgd_values[0]
    assert drop > 0.10, f"Cgd dropped only {drop*100:.1f}% — слишком слабая нелинейность"


def test_cgd_at_cold_equals_cgd0(model: ChargeModel) -> None:
    """В cold-FET (Vgs ≪ Vth) Cgd → Cgd0 (sigmoid_g → 0)."""
    cgd_cold = model.cgd_at(model.params.vth_v - 5.0, 0.0)
    cgd0 = model.params.cgd0_f
    rel_err = abs(cgd_cold - cgd0) / cgd0
    assert rel_err < 0.01, f"Cgd cold-FET deviates from Cgd0: {rel_err*100:.2f}%"


def test_cgs_increases_above_threshold(model: ChargeModel) -> None:
    """Cgs должна возрастать при открытии канала (k_g > 0)."""
    vds = 5.0
    cgs_below = model.cgs_at(-4.0, vds)  # глубоко ниже Vth=-2.8
    cgs_above = model.cgs_at(0.0, vds)   # открытый канал
    assert cgs_above > cgs_below, (
        f"Cgs not increasing above Vth: below={cgs_below*1e15:.2f}fF, "
        f"above={cgs_above*1e15:.2f}fF"
    )


# ---------------------------------------------------------------------------
# 6. Linear limit: при k_g = k_d = k_gd = 0 модель строго π-линейная
# ---------------------------------------------------------------------------


def test_linear_limit_recovers_pi_model() -> None:
    """При нулевых k_* модель сводится к чистой π-схеме."""
    cgs0, cgd0, cds0 = 200e-15, 70e-15, 35e-15
    model = ChargeModel(
        ChargeParams(
            cgs0_f=cgs0,
            cgd0_f=cgd0,
            cds0_f=cds0,
            vth_v=-2.5,
            k_g=0.0,
            k_d=0.0,
            k_gd=0.0,
        )
    )
    for vgs, vds in BIAS_GRID:
        m = model.capacitance_matrix(vgs, vds)
        assert abs(m.cgs_f - cgs0) < 1e-20
        assert abs(m.cgd_f - cgd0) < 1e-20
        assert abs(m.cds_f - cds0) < 1e-20


# ---------------------------------------------------------------------------
# 7. Backward compat: каpacitances() и LinearChargeModel
# ---------------------------------------------------------------------------


def test_capacitances_returns_capacitance_set(model: ChargeModel) -> None:
    """capacitances(...) выдаёт CapacitanceSet с положительными значениями."""
    caps = model.capacitances(-1.5, 10.0)
    assert caps.cgs_f > 0
    assert caps.cgd_f > 0
    assert caps.cds_f > 0
    assert caps.method == "charge_model"


def test_to_extraction_linear_model_consistent(model: ChargeModel) -> None:
    """LinearChargeModel должен использовать cgs0, cgd0, cds0."""
    lin = model.to_extraction_linear_model()
    assert lin.cgs_f == model.params.cgs0_f
    assert lin.cgd_f == model.params.cgd0_f
    assert lin.cds_f == model.params.cds0_f


# ---------------------------------------------------------------------------
# 8. Параметрические границы
# ---------------------------------------------------------------------------


def test_invalid_kgd_raises() -> None:
    """k_gd ≥ 1 → Cgd_eff может стать ≤ 0; должно отвергаться."""
    with pytest.raises(ValueError, match="k_gd"):
        ChargeParams(cgs0_f=200e-15, cgd0_f=70e-15, cds0_f=35e-15, k_gd=1.0)


def test_invalid_capacitance_raises() -> None:
    with pytest.raises(ValueError, match="capacitances"):
        ChargeParams(cgs0_f=-1e-15, cgd0_f=70e-15, cds0_f=35e-15)
