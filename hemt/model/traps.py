"""
Модель поверхностных ловушек для SPICE.

Шаг 2.4 (раздел 3.4) — ловушки в буфере и под затвором.

Научная новизна №2:
    Энергетическое распределение Ec → дискретный набор RC-уровней
    с поведенческими источниками (B-sources) в netlist.

Динамика каждого уровня i:
    dQ_i/dt = (Qss_i − Q_i) / τ_i(Ec_i, T)
    τ_i = trap_time_constant(Ec_i, Nt, σ, T)   # из шага 1.5

Дисперсия gm (согласована с экстракцией):
    gm(t) = gm_min + (gm_max − gm_min) · Σ w_i · exp(−t/τ_i)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum

import numpy as np
import pandas as pd

from hemt.extraction.traps import (
    TrapFitResult,
    TrapParams,
    trap_time_constant,
)

__all__ = [
    "TrapLocation",
    "TrapLevelState",
    "DistributedTrapParams",
    "TrapRcElement",
    "DistributedTrapModel",
    "distributed_trap_from_fit",
    "default_gan_4x25_traps",
]


class TrapLocation(str, Enum):
    """Расположение ловушечного уровня в структуре HEMT."""

    GATE = "gate"
    BUFFER = "buffer"


@dataclass(frozen=True)
class TrapLevelState:
    """
    Один уровень энергетического распределения ловушек.

    Attributes:
        ec_ev: Энергия ловушки, эВ.
        weight: Доля в распределении (Σw_i = 1).
        nt_m3: Эффективная плотность Nt·w_i, м⁻³.
        tau_s: Время релаксации при T_ref, с.
        q_max_c: Максимальный заряд уровня, Кл.
        location: gate или buffer.
    """

    ec_ev: float
    weight: float
    nt_m3: float
    tau_s: float
    q_max_c: float
    location: TrapLocation = TrapLocation.GATE


@dataclass(frozen=True)
class DistributedTrapParams:
    """Параметры распределённой ловушечной модели."""

    levels: tuple[TrapLevelState, ...]
    sigma_m2: float
    total_nt_m3: float
    temperature_k: float = 300.0
    vfill_v: float = 0.35

    def to_dict(self) -> dict:
        return {
            "sigma_m2": self.sigma_m2,
            "total_nt_m3": self.total_nt_m3,
            "temperature_k": self.temperature_k,
            "vfill_v": self.vfill_v,
            "levels": [asdict(lv) for lv in self.levels],
        }


@dataclass(frozen=True)
class TrapRcElement:
    """RC-эквивалент одного уровня для SPICE."""

    name: str
    capacitance_f: float
    resistance_ohm: float
    tau_s: float
    ec_ev: float
    weight: float
    location: TrapLocation
    node_pos: str = "gi"
    node_neg: str = "si"


class DistributedTrapModel:
    """
    Распределённая модель ловушек с дискретизацией по Ec.

    Example:
        >>> model = default_gan_4x25_traps()
        >>> model.gm_pulse_factor(1e-6)
        0.0...
    """

    def __init__(self, params: DistributedTrapParams) -> None:
        if not params.levels:
            raise ValueError("DistributedTrapParams.levels must not be empty")
        wsum = sum(lv.weight for lv in params.levels)
        if abs(wsum - 1.0) > 1e-6:
            raise ValueError(f"trap level weights must sum to 1, got {wsum}")
        self.params = params

    @classmethod
    def from_trap_params(
        cls,
        trap: TrapParams,
        *,
        n_levels: int = 5,
        ec_spread_ev: float = 0.10,
        temperature_k: float = 300.0,
        q_max_c: float = 1.2e-12,
        gate_fraction: float = 0.65,
    ) -> DistributedTrapModel:
        """
        Построить распределённую модель из экстрагированных TrapParams.

        Энергии Ec_i равномерно покрывают [Ec−Δ, Ec+Δ];
        веса w_i ∝ exp(−½((Ec_i−Ec)/σ_E)²).

        Args:
            trap: Параметры из шага 1.5.
            n_levels: Число дискретных уровней.
            ec_spread_ev: Ширина распределения по энергии, эВ.
            temperature_k: Температура для τ_i.
            q_max_c: Суммарный максимальный заряд ловушек, Кл.
            gate_fraction: Доля уровней под затвором (остальное — buffer).

        Returns:
            DistributedTrapModel.
        """
        if n_levels < 1:
            raise ValueError("n_levels must be >= 1")
        ec0 = trap.ec_ev
        if n_levels == 1:
            ec_vals = np.array([ec0])
        else:
            ec_vals = np.linspace(ec0 - ec_spread_ev / 2, ec0 + ec_spread_ev / 2, n_levels)
        sigma_e = max(ec_spread_ev / 4, 0.01)
        weights = np.exp(-0.5 * ((ec_vals - ec0) / sigma_e) ** 2)
        weights /= weights.sum()

        n_gate = max(1, int(round(n_levels * gate_fraction)))
        levels: list[TrapLevelState] = []
        for i, (ec_i, w_i) in enumerate(zip(ec_vals, weights)):
            loc = TrapLocation.GATE if i < n_gate else TrapLocation.BUFFER
            tau_i = trap_time_constant(
                float(ec_i), trap.nt_m3, trap.sigma_m2, temperature_k
            )
            levels.append(
                TrapLevelState(
                    ec_ev=float(ec_i),
                    weight=float(w_i),
                    nt_m3=trap.nt_m3 * float(w_i),
                    tau_s=tau_i,
                    q_max_c=q_max_c * float(w_i),
                    location=loc,
                )
            )

        return cls(
            DistributedTrapParams(
                levels=tuple(levels),
                sigma_m2=trap.sigma_m2,
                total_nt_m3=trap.nt_m3,
                temperature_k=temperature_k,
            )
        )

    @property
    def n_levels(self) -> int:
        return len(self.params.levels)

    def level_taus(self, temperature_k: float | None = None) -> np.ndarray:
        """Пересчитать τ_i при температуре T (Arrhenius)."""
        t_k = temperature_k if temperature_k is not None else self.params.temperature_k
        trap = TrapParams(
            ec_ev=0.0,
            nt_m3=self.params.total_nt_m3,
            sigma_m2=self.params.sigma_m2,
        )
        taus = np.array(
            [
                trap_time_constant(lv.ec_ev, trap.nt_m3, trap.sigma_m2, t_k)
                for lv in self.params.levels
            ]
        )
        return taus

    def steady_state_charge(
        self,
        vgs_v: float,
        vds_v: float,
        *,
        vth_v: float = -2.8,
    ) -> np.ndarray:
        """
        Стационарный заряд Qss_i по уровням.

        Qss_i = Qmax_i · tanh(Vgse⁺ / Vfill) · (1 + 0.1·tanh(Vds/Vfill)).
        """
        p = self.params
        vgse = max(vgs_v - vth_v, 0.0)
        gate_fill = np.tanh(vgse / p.vfill_v)
        drain_boost = 1.0 + 0.1 * np.tanh(max(vds_v, 0.0) / p.vfill_v)
        return np.array([lv.q_max_c * gate_fill * drain_boost for lv in p.levels])

    def dq_dt(
        self,
        q_trap: np.ndarray,
        vgs_v: float,
        vds_v: float,
        *,
        temperature_k: float | None = None,
    ) -> np.ndarray:
        """dQ_i/dt для каждого уровня."""
        q_trap = np.asarray(q_trap, dtype=float)
        if q_trap.shape != (self.n_levels,):
            raise ValueError(f"q_trap must have shape ({self.n_levels},)")
        qss = self.steady_state_charge(vgs_v, vds_v)
        taus = self.level_taus(temperature_k)
        return (qss - q_trap) / taus

    def step(
        self,
        q_trap: np.ndarray,
        dt_s: float,
        vgs_v: float,
        vds_v: float,
        *,
        temperature_k: float | None = None,
    ) -> np.ndarray:
        """Явный шаг Эйлера для Q_trap."""
        return q_trap + self.dq_dt(q_trap, vgs_v, vds_v, temperature_k=temperature_k) * dt_s

    def gm_pulse_factor(self, pulse_width_s: float | np.ndarray) -> np.ndarray:
        """
        Взвешенный фактор exp(−t/τ_i) для дисперсии gm.

        gm(t) = gm_min + (gm_max − gm_min) · factor(t).
        """
        t = np.asarray(pulse_width_s, dtype=float)
        p = self.params
        factor = np.zeros_like(t, dtype=float)
        for lv in p.levels:
            factor += lv.weight * np.exp(-t / lv.tau_s)
        return factor

    def gm_from_pulse_width(
        self,
        pulse_width_s: float | np.ndarray,
        gm_max_s: float,
        gm_min_s: float,
    ) -> np.ndarray:
        """Крутизна gm с учётом распределённых ловушек."""
        f = self.gm_pulse_factor(pulse_width_s)
        return gm_min_s + (gm_max_s - gm_min_s) * f

    def ids_scale_factor(self, q_trap: np.ndarray) -> float:
        """
        Масштаб Ids/gm из-за заполнения ловушек.

        factor = 1 − Σ Q_i / Σ Qmax_i  (0…1).
        """
        q_trap = np.asarray(q_trap, dtype=float)
        q_max = sum(lv.q_max_c for lv in self.params.levels)
        if q_max <= 0:
            return 1.0
        fill = float(np.clip(np.sum(q_trap) / q_max, 0.0, 1.0))
        return 1.0 - 0.35 * fill

    def rc_elements(self) -> tuple[TrapRcElement, ...]:
        """
        RC-эквиваленты для SPICE (C = Qmax/Vref, R = τ/C).

        Vref = vfill_v — опорное напряжение заполнения.
        """
        vref = max(self.params.vfill_v, 0.05)
        elements: list[TrapRcElement] = []
        for i, lv in enumerate(self.params.levels):
            c_f = max(lv.q_max_c / vref, 1e-18)
            r_ohm = lv.tau_s / c_f
            elements.append(
                TrapRcElement(
                    name=f"trap_{i+1}",
                    capacitance_f=c_f,
                    resistance_ohm=r_ohm,
                    tau_s=lv.tau_s,
                    ec_ev=lv.ec_ev,
                    weight=lv.weight,
                    location=lv.location,
                )
            )
        return tuple(elements)

    def to_dataframe(self) -> pd.DataFrame:
        """Таблица уровней для ноутбука / диссертации."""
        rows = []
        for lv in self.params.levels:
            rows.append(
                {
                    "ec_ev": lv.ec_ev,
                    "weight": lv.weight,
                    "nt_m3": lv.nt_m3,
                    "tau_us": lv.tau_s * 1e6,
                    "q_max_fC": lv.q_max_c * 1e15,
                    "location": lv.location.value,
                }
            )
        return pd.DataFrame(rows)

    def netlist_trap_subckt(self, name: str = "TRAP_DIST") -> str:
        """
        Текст SPICE-subckt с RC-уровнями и B-источниками (для шага 2.6).

        Узлы: gi, si — затвор и исток intrinsic; q<i> — узлы заряда уровня i.
        """
        lines = [f"* Distributed trap model ({self.n_levels} levels)", f".subckt {name} gi si"]
        rc = self.rc_elements()
        for elem in rc:
            q_node = f"q_{elem.name}"
            qss_node = f"qss_{elem.name}"
            c_f = elem.capacitance_f
            r_ohm = elem.resistance_ohm
            lines.append(
                f"C{elem.name} {q_node} si {c_f:.6e}  "
                f"* Ec={elem.ec_ev:.3f} eV, w={elem.weight:.3f}, {elem.location.value}"
            )
            lines.append(f"R{elem.name} {qss_node} {q_node} {r_ohm:.6e}")
            lines.append(
                f"B{elem.name} {qss_node} si "
                f"I=({elem.weight:.4f})*tanh(V(gi,si)/{self.params.vfill_v:.3f})"
            )
            lines.append(
                f"Btrap_i{elem.name[-1]} gi si "
                f"I=(V({qss_node})-V({q_node}))/ {r_ohm:.6e}"
            )
        lines.append(".ends")
        return "\n".join(lines)


def distributed_trap_from_fit(
    fit: TrapFitResult,
    *,
    n_levels: int = 5,
    ec_spread_ev: float = 0.10,
    q_max_c: float = 1.2e-12,
) -> DistributedTrapModel:
    """Собрать модель из результата экстракции (шаг 1.5)."""
    return DistributedTrapModel.from_trap_params(
        fit.params,
        n_levels=n_levels,
        ec_spread_ev=ec_spread_ev,
        temperature_k=300.0,
        q_max_c=q_max_c,
    )


def default_gan_4x25_traps() -> DistributedTrapModel:
    """Эталонная распределённая модель GaN 4×25 µm."""
    trap = TrapParams(ec_ev=0.32, nt_m3=7e21, sigma_m2=1.2e-20)
    return DistributedTrapModel.from_trap_params(trap, n_levels=5)
