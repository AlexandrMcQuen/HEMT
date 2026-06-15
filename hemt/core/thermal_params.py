"""
Параметры тепловой подцепи HEMT.

Шаг 1.6 / 3.5 — Rth, Cth для модели саморазогрева.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

__all__ = ["ThermalParams"]


@dataclass(frozen=True)
class ThermalParams:
    """
    Тепловая RC-подцепь.

    Attributes:
        rth_k_per_w: Тепловое сопротивление, К/Вт.
        cth_j_per_k: Тепловая ёмкость, Дж/К.
    """

    rth_k_per_w: float
    cth_j_per_k: float

    @property
    def tau_s(self) -> float:
        """Тепловая постоянная времени tau_th = Rth * Cth, с."""
        return self.rth_k_per_w * self.cth_j_per_k

    def to_dict(self) -> dict[str, float]:
        return {
            "rth_k_per_w": self.rth_k_per_w,
            "cth_j_per_k": self.cth_j_per_k,
            "tau_s": self.tau_s,
        }
