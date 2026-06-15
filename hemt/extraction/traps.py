"""
Определение параметров рекомбинационных ловушек (Ec, Nt, sigma).

Шаг 1.5 (раздел 2.5) — пульсирующие I-V, переходные процессы gm(t).

Модель дисперсии крутизны:
    gm(t) = gm_min + (gm_max - gm_min) * exp(-t / tau)

Время релаксации связано с энергией ловушки:
    tau = 1 / (sigma * v_th * Nc * exp(-Ec / (k_B T)))
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, nnls

__all__ = [
    "TrapParams",
    "TrapFitResult",
    "TrapDistribution",
    "TrapDistributionFit",
    "KB_EV_PER_K",
    "V_TH_M_S",
    "NC_M3",
    "trap_time_constant",
    "emission_rate",
    "estimate_ec_from_tau",
    "fit_gm_pulse_dispersion",
    "fit_gm_transient",
    "fit_trap_params",
    "fit_trap_params_from_transient",
    "fit_trap_distribution_nnls",
    "build_tau_grid_log",
    "synthesize_multi_exponential_transient",
]


KB_EV_PER_K = 8.617333262e-5  # Больцман, эВ/К
V_TH_M_S = 1.0e7  # тепловая скорость, м/с (для sigma в расширенных моделях)
TRAP_LAYER_M = 1e-8  # эффективная толщина, м
TAU_CALIB_S = 1.2e-10  # калибровочная константа времени, с
NT_REF_M3 = 1e22
SIGMA_REF_M2 = 1e-20


@dataclass(frozen=True)
class TrapParams:
    """
    Параметры поверхностных ловушек HEMT.

    Attributes:
        ec_ev: Энергия ловушки ниже зоны проводимости, эВ.
        nt_m3: Плотность ловушек, м^-3.
        sigma_m2: Эффективное сечение захвата, м^2.
    """

    ec_ev: float
    nt_m3: float
    sigma_m2: float

    @property
    def nt_cm3(self) -> float:
        return self.nt_m3 * 1e-6

    @property
    def sigma_cm2(self) -> float:
        return self.sigma_m2 * 1e4

    def to_dict(self) -> dict[str, float]:
        return {
            "ec_ev": self.ec_ev,
            "nt_m3": self.nt_m3,
            "sigma_m2": self.sigma_m2,
            "nt_cm3": self.nt_cm3,
            "sigma_cm2": self.sigma_cm2,
        }


@dataclass
class TrapFitResult:
    """Результат подгонки параметров ловушек."""

    params: TrapParams
    tau_s: float
    gm_max_s: float
    gm_min_s: float
    rmse: float
    method: str

    def to_dict(self) -> dict:
        out = asdict(self)
        out["params"] = self.params.to_dict()
        return out


def _trap_scale(nt_m3: float, sigma_m2: float) -> float:
    return (nt_m3 / NT_REF_M3) / (sigma_m2 / SIGMA_REF_M2)


def emission_rate(ec_ev: float, sigma_m2: float, temperature_k: float) -> float:
    """
    Эффективная скорость эмиссии, с^-1 (Arrhenius-масштаб).

    e_n ≈ exp(Ec / kT) / tau_ref_eff
    """
    if temperature_k <= 0:
        raise ValueError("temperature_k must be positive")
    tau_at_ref = TAU_CALIB_S * (sigma_m2 / SIGMA_REF_M2)
    return float(np.exp(ec_ev / (KB_EV_PER_K * temperature_k)) / max(tau_at_ref, 1e-30))


def trap_time_constant(
    ec_ev: float,
    nt_m3: float,
    sigma_m2: float,
    temperature_k: float,
    layer_m: float = TRAP_LAYER_M,
) -> float:
    """
    Время релаксации ловушечной дисперсии, с (Arrhenius).

    tau = tau_calib * (Nt/Nt_ref) / (sigma/sigma_ref) * exp(Ec / kT)
    """
    _ = layer_m  # зарезервировано для 3D-расширения
    scale = _trap_scale(nt_m3, sigma_m2)
    thermal = np.exp(ec_ev / (KB_EV_PER_K * temperature_k))
    return float(TAU_CALIB_S * scale * thermal)


def estimate_ec_from_tau(
    tau_s: float,
    sigma_m2: float,
    nt_m3: float,
    temperature_k: float = 300.0,
    layer_m: float = TRAP_LAYER_M,
) -> float:
    """
    Оценка Ec из подогнанного tau (обратная формула к trap_time_constant).

    Args:
        tau_s: Подогнанное время релаксации, с.
        sigma_m2: Сечение захвата (из технологии или фиксированное).
        nt_m3: Плотность ловушек (из технологии или фиксированная).
        temperature_k: Температура, К.

    Returns:
        Ec, эВ.
    """
    _ = layer_m
    if tau_s <= 0:
        raise ValueError("tau_s must be positive")
    tau_ref_eff = TAU_CALIB_S * _trap_scale(nt_m3, sigma_m2)
    if tau_s < tau_ref_eff:
        raise ValueError("tau too small for given nt/sigma")
    thermal = tau_s / tau_ref_eff
    if thermal <= 0:
        raise ValueError("invalid tau ratio")
    ec_ev = KB_EV_PER_K * temperature_k * float(np.log(thermal))
    return max(ec_ev, 0.0)


def _gm_pulse_model(t: np.ndarray, gm_min: float, delta: float, tau: float) -> np.ndarray:
    """gm(t) = gm_min + delta * exp(-t/tau)."""
    return gm_min + delta * np.exp(-t / tau)


def fit_gm_pulse_dispersion(
    pulse_width_s: np.ndarray,
    gm_s: np.ndarray,
) -> tuple[float, float, float, float]:
    """
    Подгонка tau, gm_min, gm_max по дисперсии gm от длительности импульса.

    Returns:
        (tau_s, gm_min, gm_max, rmse).
    """
    t = np.asarray(pulse_width_s, dtype=float)
    gm = np.asarray(gm_s, dtype=float)
    if t.shape != gm.shape or len(t) < 3:
        raise ValueError("need >= 3 matching points for gm pulse fit")

    gm_min0 = float(np.min(gm))
    gm_max0 = float(np.max(gm))
    delta0 = max(gm_max0 - gm_min0, 1e-6)
    tau0 = float(np.median(t[t > 0])) if np.any(t > 0) else 1e-6

    popt, _ = curve_fit(
        _gm_pulse_model,
        t,
        gm,
        p0=(gm_min0, delta0, tau0),
        bounds=([0, 0, 1e-12], [np.inf, np.inf, np.inf]),
        maxfev=10000,
    )
    gm_min, delta, tau = popt
    gm_max = gm_min + delta
    fit = _gm_pulse_model(t, gm_min, delta, tau)
    rmse = float(np.sqrt(np.mean((fit - gm) ** 2)))
    return float(tau), float(gm_min), float(gm_max), rmse


def fit_gm_transient(
    time_s: np.ndarray,
    gm_t: np.ndarray,
) -> tuple[float, float, float, float]:
    """
    Подгонка переходного процесса gm(t) = gm_f + (gm_i - gm_f)*exp(-t/tau).

    Returns:
        (tau_s, gm_final, gm_initial, rmse).
    """
    t = np.asarray(time_s, dtype=float)
    gm = np.asarray(gm_t, dtype=float)
    if len(t) < 3:
        raise ValueError("need >= 3 points for transient fit")

    gm_f0 = float(gm[-1])
    gm_i0 = float(gm[0])
    delta0 = gm_i0 - gm_f0
    tau0 = float(t[len(t) // 2]) if t[-1] > 0 else 1e-6

    def model(t_arr, gm_f, delta, tau):
        return gm_f + delta * np.exp(-t_arr / tau)

    popt, _ = curve_fit(
        model,
        t,
        gm,
        p0=(gm_f0, delta0, tau0),
        bounds=([-np.inf, -np.inf, 1e-12], [np.inf, np.inf, np.inf]),
        maxfev=10000,
    )
    gm_f, delta, tau = popt
    fit = model(t, gm_f, delta, tau)
    rmse = float(np.sqrt(np.mean((fit - gm) ** 2)))
    return float(tau), float(gm_f), float(gm_f + delta), rmse


def fit_trap_params(
    pulsed_iv: pd.DataFrame,
    temperature_k: float = 300.0,
    sigma_m2: float = 1e-20,
    nt_m3: float = 5e24,
) -> TrapFitResult:
    """
    Экстракция параметров ловушек из pulsed I-V / gm дисперсии.

    Args:
        pulsed_iv: DataFrame с pulse_width_s и gm_s (или id_a для расчёта gm).
        temperature_k: Температура измерения, К.
        sigma_m2: Сечение захвата (фиксированное при отсутствии T-зависимости).
        nt_m3: Плотность ловушек для обратного расчёта Ec.

    Returns:
        TrapFitResult.
    """
    if "gm_s" in pulsed_iv.columns:
        gm = pulsed_iv["gm_s"].to_numpy(dtype=float)
    else:
        raise ValueError("pulsed_iv must contain gm_s column for trap extraction")

    t = pulsed_iv["pulse_width_s"].to_numpy(dtype=float)
    tau, gm_min, gm_max, rmse = fit_gm_pulse_dispersion(t, gm)
    ec_ev = estimate_ec_from_tau(tau, sigma_m2, nt_m3, temperature_k)

    params = TrapParams(ec_ev=ec_ev, nt_m3=nt_m3, sigma_m2=sigma_m2)
    return TrapFitResult(
        params=params,
        tau_s=tau,
        gm_max_s=gm_max,
        gm_min_s=gm_min,
        rmse=rmse,
        method="pulsed_iv_dispersion",
    )


def fit_trap_params_from_transient(
    time_s: np.ndarray,
    gm_t: np.ndarray,
    temperature_k: float = 300.0,
    sigma_m2: float = 1e-20,
    nt_m3: float = 5e24,
) -> TrapFitResult:
    """
    Экстракция параметров ловушек из переходного процесса gm(t).

    Args:
        time_s: Время после смены смещения, с.
        gm_t: Крутизна gm(t), См.
        temperature_k: Температура, К.
        sigma_m2: Сечение захвата, м^2.
        nt_m3: Плотность ловушек, м^-3.

    Returns:
        TrapFitResult.
    """
    tau, gm_f, gm_i, rmse = fit_gm_transient(time_s, gm_t)
    ec_ev = estimate_ec_from_tau(tau, sigma_m2, nt_m3, temperature_k)
    params = TrapParams(ec_ev=ec_ev, nt_m3=nt_m3, sigma_m2=sigma_m2)
    return TrapFitResult(
        params=params,
        tau_s=tau,
        gm_max_s=gm_i,
        gm_min_s=gm_f,
        rmse=rmse,
        method="gm_transient",
    )


# ---------------------------------------------------------------------------
# Distributed trap spectrum (научная новизна №2):
# восстановление плотности распределения амплитуд ловушек по τ через NNLS
# с регуляризацией Тихонова. Решается обратная некорректная задача:
#
#     gm(t) ≈ gm_∞ + Σ_i a_i · exp(-t / τ_i),    a_i ≥ 0
#
# где τ_i — фиксированная log-сетка времён, a_i — амплитуда i-й «полки».
# Это даёт распределение S(τ) (или S(Ec) через Arrhenius),
# которое затем дискретизируется в SPICE как набор RC-секций.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrapDistribution:
    """
    Дискретное распределение амплитуд ловушек по постоянным времени.

    Attributes:
        tau_grid_s: Лог-сетка постоянных времени, с (n).
        amplitude_s: Амплитуды a_i ≥ 0, См (n) — вклад каждой τ в Δgm.
        gm_baseline_s: Установившаяся gm_∞, См.
        ec_grid_ev: Опц. соответствующие энергии Ec, эВ (если T известна).
        temperature_k: Температура измерения, К.
    """

    tau_grid_s: np.ndarray
    amplitude_s: np.ndarray
    gm_baseline_s: float
    ec_grid_ev: np.ndarray | None
    temperature_k: float

    @property
    def total_amplitude_s(self) -> float:
        """Σ a_i — общий «вес» всех ловушек."""
        return float(np.sum(self.amplitude_s))

    @property
    def mean_tau_s(self) -> float:
        """Средневзвешенная τ̄ = Σ a_i τ_i / Σ a_i."""
        s = self.total_amplitude_s
        if s == 0:
            return 0.0
        return float(np.sum(self.amplitude_s * self.tau_grid_s) / s)

    @property
    def n_significant_levels(self) -> int:
        """Число τ-узлов, где a_i > 1 % от max(a_i)."""
        if self.amplitude_s.size == 0:
            return 0
        thr = 0.01 * float(np.max(self.amplitude_s))
        return int(np.sum(self.amplitude_s > thr))

    def predict(self, time_s: np.ndarray) -> np.ndarray:
        """gm(t) при заданном распределении (для проверки качества фита)."""
        t = np.asarray(time_s, dtype=float)
        kernel = np.exp(-t[:, None] / self.tau_grid_s[None, :])
        return self.gm_baseline_s + kernel @ self.amplitude_s


@dataclass(frozen=True)
class TrapDistributionFit:
    """Результат NNLS-распределительной экстракции."""

    distribution: TrapDistribution
    rmse: float
    regularization: float
    residual_norm: float
    n_iterations: int
    method: str

    def to_dict(self) -> dict:
        return {
            "tau_grid_s": self.distribution.tau_grid_s.tolist(),
            "amplitude_s": self.distribution.amplitude_s.tolist(),
            "gm_baseline_s": self.distribution.gm_baseline_s,
            "temperature_k": self.distribution.temperature_k,
            "rmse": self.rmse,
            "regularization": self.regularization,
            "residual_norm": self.residual_norm,
            "n_iterations": self.n_iterations,
            "method": self.method,
        }


def build_tau_grid_log(
    tau_min_s: float = 1e-7,
    tau_max_s: float = 1e-1,
    n_points: int = 41,
) -> np.ndarray:
    """
    Лог-сетка постоянных времени для NNLS-инверсии.

    Args:
        tau_min_s: Нижняя τ — около минимального времени измерения.
        tau_max_s: Верхняя τ — около длительности всего эксперимента.
        n_points: Число узлов (рекомендуется 30–60 для хорошего разрешения).

    Returns:
        log-сетка из ``n_points`` τ-значений, с.
    """
    if tau_min_s <= 0 or tau_max_s <= tau_min_s:
        raise ValueError("require 0 < tau_min < tau_max")
    return np.logspace(np.log10(tau_min_s), np.log10(tau_max_s), n_points)


def _tikhonov_augmented_system(
    kernel: np.ndarray,
    rhs: np.ndarray,
    regularization: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Расширенная система для Тихоновской NNLS:

        minimise  || [K; sqrt(λ) · I ] · a − [b; 0] ||²,  a ≥ 0.

    Возвращает (A_aug, b_aug) для подачи в ``scipy.optimize.nnls``.
    """
    n = kernel.shape[1]
    a_aug = np.vstack([kernel, np.sqrt(regularization) * np.eye(n)])
    b_aug = np.concatenate([rhs, np.zeros(n)])
    return a_aug, b_aug


def fit_trap_distribution_nnls(
    time_s: np.ndarray,
    gm_t: np.ndarray,
    *,
    tau_grid_s: np.ndarray | None = None,
    n_tau: int = 41,
    regularization: float = 1e-6,
    temperature_k: float = 300.0,
    sigma_m2: float = 1e-20,
    nt_m3: float = 5e24,
) -> TrapDistributionFit:
    """
    NNLS + Тихоновское восстановление распределения ловушек по τ.

    Решает некорректную обратную задачу::

        gm(t_j) = gm_∞ + Σ_i a_i · exp(-t_j / τ_i),    a_i ≥ 0

    где τ_i — лог-сетка, a_i — искомые амплитуды (См). Регуляризация
    штрафует крупные ‖a‖² и стабилизирует решение к измерительному шуму.

    Полученное S(τ) пересчитывается в S(Ec) через формулу
    ``Ec = kT·ln(τ / τ_calib)``.

    Args:
        time_s: Времена измерения (n_t,), с.
        gm_t: gm(t), См (n_t,).
        tau_grid_s: Опц. явная лог-сетка τ; если None — строится автоматически.
        n_tau: Число точек τ при автоматическом построении сетки.
        regularization: Параметр Тихонова λ (типично 1e-8 … 1e-4).
        temperature_k: Температура для перевода τ → Ec, К.
        sigma_m2: Калибровочное сечение захвата (используется в Ec-сетке).
        nt_m3: Калибровочная плотность ловушек.

    Returns:
        ``TrapDistributionFit`` с распределением и диагностикой.
    """
    t = np.asarray(time_s, dtype=float).ravel()
    g = np.asarray(gm_t, dtype=float).ravel()
    if t.shape != g.shape or t.size < 5:
        raise ValueError("need ≥5 matching (time_s, gm_t) points")

    # Нормировать к gm_∞: оценка как минимум g[end] либо robust-минимум.
    gm_inf = float(np.min(g[-max(3, len(g) // 10):]))
    rhs = g - gm_inf  # должно быть ≥ 0 при правильном выборе gm_inf

    if tau_grid_s is None:
        # автонастройка диапазона: 1/4 минимального dt … 4× длительности
        dt_min = float(np.min(np.diff(np.sort(t)))) if len(t) > 1 else 1e-7
        tau_min = max(0.25 * dt_min, 1e-9)
        tau_max = max(4.0 * float(t[-1] - t[0]), 10.0 * tau_min)
        tau_grid_s = build_tau_grid_log(tau_min, tau_max, n_tau)
    tau_grid_s = np.asarray(tau_grid_s, dtype=float)

    # Ядро: K[j, i] = exp(-t_j / τ_i)
    kernel = np.exp(-t[:, None] / tau_grid_s[None, :])

    a_aug, b_aug = _tikhonov_augmented_system(kernel, rhs, regularization)
    amplitude, residual_norm = nnls(a_aug, b_aug, maxiter=20 * len(tau_grid_s))

    fit = gm_inf + kernel @ amplitude
    rmse = float(np.sqrt(np.mean((fit - g) ** 2)))

    # τ → Ec через калибровочную формулу (как в trap_time_constant).
    tau_ref = TAU_CALIB_S * _trap_scale(nt_m3, sigma_m2)
    with np.errstate(invalid="ignore", divide="ignore"):
        ec_grid = KB_EV_PER_K * temperature_k * np.log(np.maximum(tau_grid_s / tau_ref, 1e-30))
    ec_grid = np.maximum(ec_grid, 0.0)

    distribution = TrapDistribution(
        tau_grid_s=tau_grid_s,
        amplitude_s=np.asarray(amplitude, dtype=float),
        gm_baseline_s=gm_inf,
        ec_grid_ev=ec_grid,
        temperature_k=temperature_k,
    )
    return TrapDistributionFit(
        distribution=distribution,
        rmse=rmse,
        regularization=float(regularization),
        residual_norm=float(residual_norm),
        n_iterations=0,  # scipy.nnls не возвращает счётчик итераций
        method="nnls_tikhonov",
    )


def synthesize_multi_exponential_transient(
    time_s: np.ndarray,
    tau_levels_s: list[float] | np.ndarray,
    amplitudes_s: list[float] | np.ndarray,
    gm_baseline_s: float,
    noise_std_s: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Синтез gm(t) с заданным распределением ловушек (для round-trip-тестов).

    Args:
        time_s: Времена, с.
        tau_levels_s: Известные постоянные времени отдельных уровней, с.
        amplitudes_s: Соответствующие амплитуды, См.
        gm_baseline_s: Установившаяся gm_∞, См.
        noise_std_s: σ-шум измерения, См.
        rng: Генератор случайных чисел (для воспроизводимости).

    Returns:
        gm(t), См.
    """
    t = np.asarray(time_s, dtype=float)
    tau = np.asarray(tau_levels_s, dtype=float)
    a = np.asarray(amplitudes_s, dtype=float)
    if tau.shape != a.shape:
        raise ValueError("tau_levels_s and amplitudes_s must have equal length")
    g = gm_baseline_s + np.exp(-t[:, None] / tau[None, :]) @ a
    if noise_std_s > 0:
        rng = rng or np.random.default_rng()
        g = g + rng.normal(0.0, noise_std_s, size=g.shape)
    return g
