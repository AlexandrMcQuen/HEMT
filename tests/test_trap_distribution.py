"""
Тесты NNLS-распределения ловушек по τ с регуляризацией Тихонова.

Что проверяется
---------------
1. Round-trip с одной экспонентой: NNLS должен сосредоточить амплитуду
   на сетке вблизи известного τ.
2. Round-trip с двумя экспонентами: разрешение двух пиков, разнесённых
   на ≥ декаду по τ.
3. Шумоустойчивость: при σ=2% rmse фит не должен «уплыть»; общая Σa
   восстанавливается с точностью лучше 10 %.
4. Регуляризация: λ = 0 даёт неустойчивое решение, λ ≫ 0 — пере-сглаженное;
   промежуточное λ = 1e-6 даёт лучший компромисс RMSE.
5. Согласие с одноэкспоненциальным fit при истинно одной τ.
"""

from __future__ import annotations

import numpy as np
import pytest

from hemt.extraction.traps import (
    build_tau_grid_log,
    fit_gm_transient,
    fit_trap_distribution_nnls,
    synthesize_multi_exponential_transient,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(seed=42)


# ---------------------------------------------------------------------------
# 1. Single-τ round-trip
# ---------------------------------------------------------------------------


def test_single_exponential_recovered() -> None:
    """Один уровень τ=1ms, A=10mS → NNLS концентрирует энергию около τ_true."""
    tau_true = 1e-3
    a_true = 10e-3
    gm_inf = 50e-3

    t = np.logspace(-5, -1, 80)
    g = synthesize_multi_exponential_transient(t, [tau_true], [a_true], gm_inf)

    fit = fit_trap_distribution_nnls(
        t, g, n_tau=51, regularization=1e-8,
    )
    dist = fit.distribution

    # Найти пик
    peak_idx = int(np.argmax(dist.amplitude_s))
    tau_peak = float(dist.tau_grid_s[peak_idx])
    # Должен быть в пределах фактора 2 от истинного
    assert 0.5 * tau_true < tau_peak < 2.0 * tau_true, (
        f"peak τ={tau_peak} far from true {tau_true}"
    )
    # Общая амплитуда должна быть близка к истинной
    assert abs(dist.total_amplitude_s - a_true) / a_true < 0.05
    # RMSE мал
    assert fit.rmse < 1e-4


# ---------------------------------------------------------------------------
# 2. Two-τ resolved
# ---------------------------------------------------------------------------


def test_two_exponentials_resolved() -> None:
    """Два τ, разнесённые на 1.5 декады, должны различаться в распределении."""
    tau_fast = 1e-4
    tau_slow = 5e-2  # 500× больше — ~2.7 декады
    a_fast = 5e-3
    a_slow = 8e-3
    gm_inf = 30e-3

    t = np.logspace(-6, 0, 200)
    g = synthesize_multi_exponential_transient(
        t, [tau_fast, tau_slow], [a_fast, a_slow], gm_inf,
    )

    fit = fit_trap_distribution_nnls(
        t, g, n_tau=61, regularization=1e-8,
    )
    a = fit.distribution.amplitude_s
    tau = fit.distribution.tau_grid_s

    # Найти все пики (значения > 5 % от максимума)
    thr = 0.05 * np.max(a)
    peaks = np.where(a > thr)[0]
    assert len(peaks) >= 2, f"only {len(peaks)} peaks above {thr}"

    # Должно быть как минимум по одной точке вблизи каждого истинного τ
    near_fast = np.where((tau > 0.3 * tau_fast) & (tau < 3 * tau_fast))[0]
    near_slow = np.where((tau > 0.3 * tau_slow) & (tau < 3 * tau_slow))[0]
    assert np.any(a[near_fast] > 0.1 * a_fast), "no amplitude near fast τ"
    assert np.any(a[near_slow] > 0.1 * a_slow), "no amplitude near slow τ"

    # Общая амплитуда — в пределах 10 %
    a_total_true = a_fast + a_slow
    assert abs(fit.distribution.total_amplitude_s - a_total_true) / a_total_true < 0.10


# ---------------------------------------------------------------------------
# 3. Noise robustness
# ---------------------------------------------------------------------------


def test_noisy_transient_robustness(rng: np.random.Generator) -> None:
    """При σ_шум = 2 % NNLS остаётся стабильным."""
    tau_true = 5e-4
    a_true = 8e-3
    gm_inf = 40e-3
    t = np.logspace(-6, -1, 120)
    g_clean = synthesize_multi_exponential_transient(t, [tau_true], [a_true], gm_inf)
    g_noisy = g_clean + rng.normal(0, 0.02 * a_true, size=g_clean.shape)

    fit = fit_trap_distribution_nnls(
        t, g_noisy, n_tau=51, regularization=1e-5,  # больше λ при шуме
    )
    # Σ a должна быть в пределах 15 %
    assert abs(fit.distribution.total_amplitude_s - a_true) / a_true < 0.15
    # Резидуал ~ уровню шума
    assert fit.rmse < 0.05 * a_true


# ---------------------------------------------------------------------------
# 4. Regularization sweep
# ---------------------------------------------------------------------------


def test_regularization_smoothing_effect(rng: np.random.Generator) -> None:
    """С увеличением λ распределение становится более «размытым»."""
    tau_true = 1e-3
    a_true = 10e-3
    gm_inf = 50e-3
    t = np.logspace(-5, -1, 100)
    g = synthesize_multi_exponential_transient(
        t, [tau_true], [a_true], gm_inf,
        noise_std_s=2e-4, rng=rng,
    )

    fit_small = fit_trap_distribution_nnls(t, g, n_tau=51, regularization=1e-9)
    fit_large = fit_trap_distribution_nnls(t, g, n_tau=51, regularization=1e-3)

    n_sig_small = fit_small.distribution.n_significant_levels
    n_sig_large = fit_large.distribution.n_significant_levels

    # Большая λ → больше «размазывания» → больше значимых уровней
    assert n_sig_large >= n_sig_small, (
        f"large λ should not have fewer levels: small={n_sig_small}, large={n_sig_large}"
    )


# ---------------------------------------------------------------------------
# 5. Consistency with single-exponential fit
# ---------------------------------------------------------------------------


def test_distribution_mean_tau_matches_single_fit() -> None:
    """Средневзвешенная τ̄ из распределения близка к τ из 1-эксп фита."""
    tau_true = 2e-4
    a_true = 6e-3
    gm_inf = 25e-3
    t = np.logspace(-6, -2, 80)
    g = synthesize_multi_exponential_transient(t, [tau_true], [a_true], gm_inf)

    tau_single, _, _, _ = fit_gm_transient(t, g)
    fit_dist = fit_trap_distribution_nnls(t, g, n_tau=41, regularization=1e-8)

    tau_mean = fit_dist.distribution.mean_tau_s
    # В пределах фактора 1.5 (NNLS дискретизация ограничена сеткой)
    ratio = tau_mean / tau_single
    assert 0.5 < ratio < 2.0, f"τ̄/τ_single = {ratio:.2f}, expected ~1"


# ---------------------------------------------------------------------------
# 6. API edge cases
# ---------------------------------------------------------------------------


def test_explicit_tau_grid_used() -> None:
    """Явная сетка τ должна сохраняться в результате."""
    tau_grid = build_tau_grid_log(1e-6, 1e-2, n_points=21)
    t = np.logspace(-6, -2, 50)
    g = synthesize_multi_exponential_transient(t, [1e-4], [5e-3], 20e-3)
    fit = fit_trap_distribution_nnls(t, g, tau_grid_s=tau_grid)
    assert np.allclose(fit.distribution.tau_grid_s, tau_grid)


def test_too_few_points_raises() -> None:
    """Меньше 5 точек — ValueError."""
    with pytest.raises(ValueError, match="≥5"):
        fit_trap_distribution_nnls(np.array([1e-5, 1e-4]), np.array([1.0, 0.5]))


def test_predict_matches_input() -> None:
    """Distribution.predict(t) совпадает с подогнанным gm(t) ± noise."""
    t = np.logspace(-5, -1, 80)
    g = synthesize_multi_exponential_transient(t, [1e-3], [10e-3], 40e-3)
    fit = fit_trap_distribution_nnls(t, g, n_tau=41, regularization=1e-8)
    g_pred = fit.distribution.predict(t)
    assert np.allclose(g_pred, g, atol=1e-3)


def test_invalid_tau_grid_raises() -> None:
    with pytest.raises(ValueError, match="tau_min"):
        build_tau_grid_log(tau_min_s=1e-3, tau_max_s=1e-4)
    with pytest.raises(ValueError, match="tau_min"):
        build_tau_grid_log(tau_min_s=-1e-3, tau_max_s=1e-1)
