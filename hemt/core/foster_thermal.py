"""
Foster-N многополюсная тепловая модель HEMT.

Шаг 3.5 (раздел 3.5) — расширение однополюсной RC-модели на ``N`` параллельно
соединённых RC-секций, каждая со своей τ_i. Это стандартное представление
переходного теплового импеданса::

    Z_th(t) = Σ_i R_i · (1 − exp(−t / τ_i)),    τ_i = R_i · C_i.

Применение
----------
Для GaN HEMT обычно требуется ``N ≥ 3``: чип (десятки мкс), подложка
(сотни мкс), корпус (мс). Расширение упрощает SPICE-моделирование пульсного
саморазогрева и снимает систематическую ошибку одно-RC аппроксимации
(до 20 % в характеристиках P_in vs P_out при коротких импульсах).

Совместимость
-------------
``FosterThermalParams.from_single_rc(rth, cth)`` создаёт N=1 объект,
полностью эквивалентный старому ``ThermalParams``. Для подгонки из
переходных данных используется ``fit_foster_thermal_lsq``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import nnls

__all__ = [
    "FosterSection",
    "FosterThermalParams",
    "fit_foster_thermal_lsq",
    "build_foster_grid",
]


@dataclass(frozen=True)
class FosterSection:
    """Одна RC-секция Foster-сети."""

    r_k_per_w: float
    c_j_per_k: float

    @property
    def tau_s(self) -> float:
        return self.r_k_per_w * self.c_j_per_k

    def to_dict(self) -> dict[str, float]:
        return {
            "r_k_per_w": self.r_k_per_w,
            "c_j_per_k": self.c_j_per_k,
            "tau_s": self.tau_s,
        }


@dataclass(frozen=True)
class FosterThermalParams:
    """
    Многополюсная Foster-сеть (N RC-секций).

    Attributes:
        sections: Список секций (R_i, C_i).
    """

    sections: tuple[FosterSection, ...]

    def __post_init__(self) -> None:
        if len(self.sections) == 0:
            raise ValueError("FosterThermalParams must have ≥1 section")
        for s in self.sections:
            if s.r_k_per_w <= 0 or s.c_j_per_k <= 0:
                raise ValueError(f"section {s} has non-positive R or C")

    @property
    def n_sections(self) -> int:
        return len(self.sections)

    @property
    def rth_total_k_per_w(self) -> float:
        """Полное стационарное Rth = Σ R_i."""
        return float(sum(s.r_k_per_w for s in self.sections))

    @property
    def cth_effective_j_per_k(self) -> float:
        """Эффективное Cth для тау_avg ≈ Rth_total/(Σ 1/τ_i · w_i)."""
        if self.rth_total_k_per_w == 0:
            return 0.0
        return float(self.tau_effective_s / self.rth_total_k_per_w)

    @property
    def tau_effective_s(self) -> float:
        """
        Средневзвешенная τ̄ = Σ R_i τ_i / Σ R_i.

        Используется для совместимости со старой одно-RC моделью.
        """
        rs = np.array([s.r_k_per_w for s in self.sections])
        ts = np.array([s.tau_s for s in self.sections])
        return float(np.sum(rs * ts) / np.sum(rs))

    @property
    def tau_grid_s(self) -> np.ndarray:
        return np.array([s.tau_s for s in self.sections])

    @property
    def r_grid_k_per_w(self) -> np.ndarray:
        return np.array([s.r_k_per_w for s in self.sections])

    @classmethod
    def from_single_rc(
        cls, rth_k_per_w: float, cth_j_per_k: float
    ) -> FosterThermalParams:
        """Создать N=1 объект из старого Rth/Cth (backward compat)."""
        return cls(sections=(FosterSection(rth_k_per_w, cth_j_per_k),))

    @classmethod
    def from_arrays(
        cls,
        r_array_k_per_w: np.ndarray | list[float],
        c_array_j_per_k: np.ndarray | list[float],
    ) -> FosterThermalParams:
        rs = np.asarray(r_array_k_per_w, dtype=float)
        cs = np.asarray(c_array_j_per_k, dtype=float)
        if rs.shape != cs.shape:
            raise ValueError("r_array and c_array must have equal shape")
        sections = tuple(FosterSection(float(r), float(c)) for r, c in zip(rs, cs))
        return cls(sections=sections)

    def delta_t_transient(
        self,
        time_s: float | np.ndarray,
        pdiss_w: float,
    ) -> np.ndarray:
        """
        ΔT(t) при ступенчатой мощности P_diss::

            ΔT(t) = P · Σ_i R_i · (1 − exp(−t/τ_i)).
        """
        t = np.asarray(time_s, dtype=float)
        rs = self.r_grid_k_per_w
        ts = self.tau_grid_s
        kernel = 1.0 - np.exp(-t[..., None] / ts)
        return float(pdiss_w) * (kernel @ rs)

    def delta_t_steady(self, pdiss_w: float) -> float:
        """Установившаяся ΔT_∞ = P · Σ R_i."""
        return float(pdiss_w) * self.rth_total_k_per_w

    def impedance_thermal(self, freq_hz: float | np.ndarray) -> np.ndarray:
        """
        Тепловой импеданс Z_th(jω) = Σ R_i / (1 + jωτ_i).

        Полезен для частотного анализа модуляции.
        """
        omega = 2.0 * np.pi * np.asarray(freq_hz, dtype=float)
        rs = self.r_grid_k_per_w
        ts = self.tau_grid_s
        z = np.zeros_like(omega, dtype=complex)
        for r, tau in zip(rs, ts):
            z += r / (1.0 + 1j * omega * tau)
        return z

    def to_dict(self) -> dict:
        return {
            "n_sections": self.n_sections,
            "rth_total_k_per_w": self.rth_total_k_per_w,
            "tau_effective_s": self.tau_effective_s,
            "sections": [s.to_dict() for s in self.sections],
        }


def build_foster_grid(
    tau_min_s: float = 1e-7,
    tau_max_s: float = 1e-2,
    n_sections: int = 5,
) -> np.ndarray:
    """Лог-равномерная сетка τ_i для Foster-фита."""
    if tau_min_s <= 0 or tau_max_s <= tau_min_s:
        raise ValueError("require 0 < tau_min < tau_max")
    return np.logspace(np.log10(tau_min_s), np.log10(tau_max_s), n_sections)


def fit_foster_thermal_lsq(
    time_s: np.ndarray,
    delta_t_k: np.ndarray,
    pdiss_w: float,
    *,
    tau_grid_s: np.ndarray | None = None,
    n_sections: int = 5,
    regularization: float = 1e-3,
) -> tuple[FosterThermalParams, dict[str, float]]:
    """
    Подгонка Foster-N сети по переходному ΔT(t) при ступенчатой P.

    Решает NNLS-задачу::

        min_{R_i ≥ 0}  || Σ_i R_i · (1 − exp(−t/τ_i)) − ΔT(t)/P ||²

    с регуляризацией Тихонова. τ_i фиксируются на лог-сетке.

    Args:
        time_s: Времена измерения, с.
        delta_t_k: Перегрев ΔT(t), К.
        pdiss_w: Постоянная мощность ступеньки, Вт.
        tau_grid_s: Опц. явная сетка τ; если None — генерируется автоматически.
        n_sections: Число секций при автоматической сетке.
        regularization: Параметр Тихонова λ для устойчивости.

    Returns:
        (FosterThermalParams, diagnostics dict).
    """
    t = np.asarray(time_s, dtype=float).ravel()
    dt = np.asarray(delta_t_k, dtype=float).ravel()
    if t.shape != dt.shape or t.size < 4:
        raise ValueError("need ≥4 matching (time, delta_T) points")
    if pdiss_w <= 0:
        raise ValueError("pdiss_w must be positive")

    if tau_grid_s is None:
        dt_min = float(np.min(np.diff(np.sort(t)))) if len(t) > 1 else 1e-7
        tau_min = max(0.5 * dt_min, 1e-9)
        tau_max = max(2.0 * float(t[-1]), 10.0 * tau_min)
        tau_grid_s = build_foster_grid(tau_min, tau_max, n_sections)
    tau_grid_s = np.asarray(tau_grid_s, dtype=float)

    rhs = dt / pdiss_w  # это уже ∑ R_i (1 - exp(-t/τ_i))
    kernel = 1.0 - np.exp(-t[:, None] / tau_grid_s[None, :])
    # Tikhonov-augmented NNLS
    n = tau_grid_s.size
    a_aug = np.vstack([kernel, np.sqrt(regularization) * np.eye(n)])
    b_aug = np.concatenate([rhs, np.zeros(n)])
    r_array, residual_norm = nnls(a_aug, b_aug, maxiter=20 * n)

    # τ_i = R_i·C_i ⇒ C_i = τ_i / R_i (для R_i ≥ ε)
    eps = 1e-9
    c_array = np.where(r_array > eps, tau_grid_s / np.maximum(r_array, eps), 0.0)

    # Удалить нулевые секции (R_i≈0) для компактности
    keep = r_array > 1e-3 * np.max(r_array) if np.max(r_array) > 0 else r_array > 0
    if not np.any(keep):
        keep = np.ones_like(r_array, dtype=bool)
    foster = FosterThermalParams.from_arrays(
        r_array[keep], c_array[keep]
    )
    fit = kernel @ r_array * pdiss_w
    rmse = float(np.sqrt(np.mean((fit - dt) ** 2)))
    diagnostics = {
        "rmse_k": rmse,
        "residual_norm": float(residual_norm),
        "regularization": float(regularization),
        "n_kept_sections": int(np.sum(keep)),
        "rth_total": foster.rth_total_k_per_w,
    }
    return foster, diagnostics
