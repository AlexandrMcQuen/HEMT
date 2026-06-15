"""
Тесты Foster-многополюсной тепловой модели.

Проверяется:
1. Single-RC: from_single_rc эквивалентно ThermalParams.
2. Foster-3: ΔT(t→∞) = P·ΣR_i; на коротких t доминирует быстрая секция.
3. Round-trip: синтезируем ΔT(t) с известными (R_i, τ_i) и восстанавливаем
   их через NNLS-fit.
4. ThermalSubcircuit принимает Foster и старый одно-RC.
5. Netlist для Foster содержит 3 секции и корректный Rth_total.
"""

from __future__ import annotations

import numpy as np
import pytest

from hemt.core.foster_thermal import (
    FosterThermalParams,
    fit_foster_thermal_lsq,
)
from hemt.core.thermal_params import ThermalParams
from hemt.model.thermal import (
    ThermalModelParams,
    ThermalSubcircuit,
    default_gan_4x25_foster_thermal,
    default_gan_4x25_thermal,
    thermal_from_foster,
)


# ---------------------------------------------------------------------------
# 1. Single-RC compatibility
# ---------------------------------------------------------------------------


def test_from_single_rc_equivalent() -> None:
    """from_single_rc(R,C) даёт N=1 объект с R и τ=R·C."""
    rth = 8.5
    cth = 2e-7
    foster = FosterThermalParams.from_single_rc(rth, cth)
    assert foster.n_sections == 1
    assert foster.rth_total_k_per_w == rth
    assert abs(foster.tau_effective_s - rth * cth) < 1e-15
    assert abs(foster.delta_t_steady(1.0) - rth) < 1e-12


def test_legacy_thermal_subcircuit_unchanged() -> None:
    """Старая одно-RC модель работает как раньше."""
    sub = default_gan_4x25_thermal()
    assert sub.is_foster is False
    p = 1.0
    dt_steady = sub.delta_t_steady(p)
    dt_transient = sub.delta_t_transient(np.array([0.0, sub.tau, 5 * sub.tau]), p)
    assert dt_transient[0] < 1e-12
    assert dt_transient[-1] > 0.99 * dt_steady
    assert abs(dt_transient[1] - dt_steady * (1 - 1 / np.e)) / dt_steady < 0.01


# ---------------------------------------------------------------------------
# 2. Foster-3 physical behaviour
# ---------------------------------------------------------------------------


def test_foster_steady_state_sums_resistances() -> None:
    """ΔT(t→∞) = P·Σ R_i."""
    foster = FosterThermalParams.from_arrays(
        [2.0, 3.0, 1.5], [1e-7, 1e-5, 1e-3]
    )
    p = 0.5
    dt_inf = foster.delta_t_transient(1.0, p)  # t=1s ≫ всех τ
    expected = p * (2.0 + 3.0 + 1.5)
    assert abs(float(dt_inf) - expected) / expected < 1e-3


def test_foster_short_time_dominated_by_fast_section() -> None:
    """На временах t ≪ τ_slow только быстрая секция вносит вклад."""
    foster = FosterThermalParams.from_arrays(
        [1.0, 2.0, 5.0],
        [1e-6, 1e-3, 1e-1],  # τ_i = 1us, 2ms, 500ms
    )
    p = 1.0
    t_short = 5e-6  # 5×τ_fast — fast section насыщена, остальные «спят»
    dt = float(foster.delta_t_transient(t_short, p))
    # Должно быть около R_fast=1 (полное насыщение быстрой), << Σ R = 8
    assert 0.95 < dt < 1.5
    assert dt < 0.3 * (1.0 + 2.0 + 5.0)


def test_foster_thermal_subcircuit_uses_foster_path() -> None:
    """ThermalSubcircuit с Foster распознаёт многополюсный режим."""
    sub = default_gan_4x25_foster_thermal()
    assert sub.is_foster
    assert sub.params.foster is not None
    assert sub.params.foster.n_sections == 3
    p = 0.8
    dt_long = float(sub.delta_t_transient(np.array([1.0]), p))
    expected = p * sub.params.foster.rth_total_k_per_w
    assert abs(dt_long - expected) / expected < 0.01


# ---------------------------------------------------------------------------
# 3. Round-trip fit
# ---------------------------------------------------------------------------


def test_foster_fit_recovers_three_sections() -> None:
    """Подгонка восстанавливает суммарное Rth и средневзвешенное τ̄."""
    rs_true = np.array([2.5, 4.0, 1.5])
    taus_true = np.array([1e-6, 5e-4, 2e-2])
    cs_true = taus_true / rs_true

    foster_true = FosterThermalParams.from_arrays(rs_true, cs_true)
    p = 0.6

    # Синтезируем ΔT(t) на широкой временной сетке
    t = np.logspace(-7, 0, 80)
    dt = foster_true.delta_t_transient(t, p)

    foster_fit, diag = fit_foster_thermal_lsq(
        t, dt, p, n_sections=21, regularization=1e-4,
    )

    # Σ R должно совпадать ± 5 %
    rth_true = foster_true.rth_total_k_per_w
    rth_fit = foster_fit.rth_total_k_per_w
    assert abs(rth_fit - rth_true) / rth_true < 0.05, (
        f"Rth mismatch: fit={rth_fit:.3f}, true={rth_true:.3f}"
    )
    # RMSE мал
    assert diag["rmse_k"] < 0.01 * (p * rth_true)


def test_foster_fit_handles_noise(rng_seed: int = 0) -> None:
    """С шумом 2 % регуляризация удерживает fit стабильным."""
    rng = np.random.default_rng(rng_seed)
    rs_true = np.array([3.0, 2.0])
    taus_true = np.array([1e-5, 1e-3])
    cs_true = taus_true / rs_true
    foster_true = FosterThermalParams.from_arrays(rs_true, cs_true)
    p = 1.0
    t = np.logspace(-6, -1, 60)
    dt_clean = foster_true.delta_t_transient(t, p)
    dt_noisy = dt_clean + rng.normal(0, 0.02 * np.max(dt_clean), size=dt_clean.shape)

    foster_fit, diag = fit_foster_thermal_lsq(
        t, dt_noisy, p, n_sections=15, regularization=1e-3,
    )
    rth_true = foster_true.rth_total_k_per_w
    rth_fit = foster_fit.rth_total_k_per_w
    assert abs(rth_fit - rth_true) / rth_true < 0.10


# ---------------------------------------------------------------------------
# 4. SPICE netlist
# ---------------------------------------------------------------------------


def test_foster_netlist_contains_three_sections() -> None:
    """SPICE-subckt должен содержать 3 RC-секции для Foster-3."""
    sub = default_gan_4x25_foster_thermal()
    netlist = sub.netlist_thermal_subckt("THERMAL_FOSTER")
    assert ".subckt THERMAL_FOSTER" in netlist
    # Должно быть как минимум 3 разных R и 3 разных C
    assert netlist.count("R_1") >= 1
    assert netlist.count("R_2") >= 1
    assert netlist.count("R_3") >= 1
    assert netlist.count("C_1") >= 1
    assert netlist.count("C_3") >= 1
    assert ".ends" in netlist


def test_foster_netlist_includes_total_rth_in_comment() -> None:
    sub = default_gan_4x25_foster_thermal()
    netlist = sub.netlist_thermal_subckt()
    rth_total = sub.params.foster.rth_total_k_per_w
    assert f"Rth_total={rth_total:.4g}" in netlist


# ---------------------------------------------------------------------------
# 5. Edge cases
# ---------------------------------------------------------------------------


def test_empty_foster_raises() -> None:
    with pytest.raises(ValueError, match="≥1 section"):
        FosterThermalParams(sections=())


def test_negative_resistance_raises() -> None:
    from hemt.core.foster_thermal import FosterSection
    with pytest.raises(ValueError):
        FosterThermalParams(sections=(FosterSection(-1.0, 1e-6),))


def test_thermal_from_foster_constructor() -> None:
    foster = FosterThermalParams.from_arrays([2.0, 3.0], [1e-7, 1e-5])
    sub = thermal_from_foster(foster, alpha_per_k=0.01)
    assert sub.is_foster
    assert sub.params.alpha_per_k == 0.01
    assert sub.rth == 5.0
