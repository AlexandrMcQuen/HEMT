"""
Подмодель саморазогрева с обратной связью по мощности.

Шаг 2.5 (раздел 3.5) — Pdiss → ΔT → модуляция Ids.

Тепловая RC-подцепь:
    Cth · d(ΔT)/dt = Pdiss − ΔT/Rth
    ΔT_ss = Pdiss · Rth

Обратная связь на ток (согласовано с шагом 1.6):
    Id = Id_iso · (1 − α · ΔT)
    (Id_iso − Id) / Id_iso = α · P · Rth · (1 − exp(−t/τ))
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hemt.core.foster_thermal import FosterThermalParams
from hemt.core.thermal_params import ThermalParams
from hemt.extraction.thermal import ThermalFitResult, thermal_delta_t_model

if TYPE_CHECKING:
    from hemt.model.dc_ids import IdsModel

__all__ = [
    "ThermalModelParams",
    "ThermalState",
    "ThermalSubcircuit",
    "thermal_from_fit",
    "thermal_from_foster",
    "default_gan_4x25_thermal",
    "default_gan_4x25_foster_thermal",
]


@dataclass(frozen=True)
class ThermalModelParams:
    """
    Параметры тепловой подцепи и обратной связи.

    Поддерживается две формы тепловой сети:
    * однополюсная: ``thermal: ThermalParams`` (Rth, Cth);
    * многополюсная Foster: ``foster: FosterThermalParams`` (N RC секций).

    При одновременной передаче приоритет имеет ``foster``.

    Attributes:
        thermal: Однополюсная RC-сеть (legacy).
        foster: Многополюсная Foster-сеть; None — использовать ``thermal``.
        alpha_per_k: Температурный коэффициент тока, 1/К.
        t_ambient_k: Температура окружающей среды, К.
        ids_floor: Минимальный коэффициент масштабирования Ids.
    """

    thermal: ThermalParams
    foster: FosterThermalParams | None = None
    alpha_per_k: float = 0.008
    t_ambient_k: float = 300.0
    ids_floor: float = 0.1

    def to_dict(self) -> dict:
        out: dict = {
            "thermal": self.thermal.to_dict(),
            "alpha_per_k": self.alpha_per_k,
            "t_ambient_k": self.t_ambient_k,
            "ids_floor": self.ids_floor,
        }
        if self.foster is not None:
            out["foster"] = self.foster.to_dict()
        return out


@dataclass(frozen=True)
class ThermalState:
    """Состояние тепловой подцепи."""

    delta_t_k: float
    t_junction_k: float
    pdiss_w: float


class ThermalSubcircuit:
    """
    Тепловая RC-подцепь и обратная связь на Ids.

    Example:
        >>> th = default_gan_4x25_thermal()
        >>> th.delta_t_steady(0.8)
        6.8
    """

    def __init__(self, params: ThermalModelParams) -> None:
        self.params = params

    @property
    def rth(self) -> float:
        """Полное стационарное Rth (Σ R_i для Foster, либо одно-RC значение)."""
        if self.params.foster is not None:
            return self.params.foster.rth_total_k_per_w
        return self.params.thermal.rth_k_per_w

    @property
    def cth(self) -> float:
        """Эффективная Cth (для Foster — приведённая к τ̄/Rth_total)."""
        if self.params.foster is not None:
            return self.params.foster.cth_effective_j_per_k
        return self.params.thermal.cth_j_per_k

    @property
    def tau(self) -> float:
        """Эффективная τ (средневзвешенная для Foster)."""
        if self.params.foster is not None:
            return self.params.foster.tau_effective_s
        return self.params.thermal.tau_s

    @property
    def is_foster(self) -> bool:
        """True, если используется многополюсная Foster-сеть."""
        return self.params.foster is not None and self.params.foster.n_sections > 1

    def pdiss(self, vds_v: float, ids_a: float) -> float:
        """Рассеиваемая мощность Pdiss = Vds⁺ · Ids⁺, Вт."""
        return max(float(vds_v), 0.0) * max(float(ids_a), 0.0)

    def delta_t_steady(self, pdiss_w: float) -> float:
        """Стационарное ΔT = P · Σ R_i, К."""
        if self.params.foster is not None:
            return self.params.foster.delta_t_steady(float(pdiss_w))
        return float(pdiss_w) * self.rth

    def delta_t_transient(
        self,
        time_s: float | np.ndarray,
        pdiss_w: float,
    ) -> np.ndarray:
        """
        ΔT(t) при ступенчатом Pdiss.

        Для Foster::

            ΔT(t) = P · Σ_i R_i (1 − exp(−t/τ_i)).
        """
        if self.params.foster is not None:
            return self.params.foster.delta_t_transient(time_s, float(pdiss_w))
        return thermal_delta_t_model(
            np.asarray(time_s, dtype=float),
            float(pdiss_w),
            self.rth,
            self.tau,
        )

    def d_delta_t_dt(self, delta_t_k: float, pdiss_w: float) -> float:
        """Производная d(ΔT)/dt из уравнения RC-подцепи."""
        if self.cth <= 0:
            return 0.0
        return (float(pdiss_w) - float(delta_t_k) / self.rth) / self.cth

    def step(self, delta_t_k: float, pdiss_w: float, dt_s: float) -> float:
        """Явный шаг Эйлера для ΔT."""
        return float(delta_t_k) + self.d_delta_t_dt(delta_t_k, pdiss_w) * float(dt_s)

    def thermal_state(self, delta_t_k: float, pdiss_w: float) -> ThermalState:
        """Полное тепловое состояние."""
        dt = float(delta_t_k)
        return ThermalState(
            delta_t_k=dt,
            t_junction_k=self.params.t_ambient_k + dt,
            pdiss_w=float(pdiss_w),
        )

    def ids_factor(self, delta_t_k: float) -> float:
        """
        Коэффициент масштабирования Ids из-за саморазогрева.

        factor = max(1 − α·ΔT, ids_floor).
        """
        factor = 1.0 - self.params.alpha_per_k * float(delta_t_k)
        return max(factor, self.params.ids_floor)

    def ids_with_thermal(self, ids_isothermal_a: float, delta_t_k: float) -> float:
        """Id с учётом саморазогрева."""
        return float(ids_isothermal_a) * self.ids_factor(delta_t_k)

    def id_depression_fraction(
        self,
        pulse_width_s: float | np.ndarray,
        pdiss_w: float,
    ) -> np.ndarray:
        """
        Относительное падение тока (Id_iso − Id) / Id_iso.

        Совпадает с моделью экстракции шага 1.6.
        """
        dt = self.delta_t_transient(pulse_width_s, pdiss_w)
        return self.params.alpha_per_k * dt

    def ids_from_pulse_width(
        self,
        pulse_width_s: float | np.ndarray,
        ids_isothermal_a: float,
        pdiss_w: float,
    ) -> np.ndarray:
        """Id(t_pulse) при пульсном саморазогреве."""
        frac = self.id_depression_fraction(pulse_width_s, pdiss_w)
        return float(ids_isothermal_a) * (1.0 - frac)

    def evaluate_with_ids_model(
        self,
        ids_model: IdsModel,
        vgs_v: float,
        vds_v: float,
        delta_t_k: float = 0.0,
    ) -> tuple[float, float, float]:
        """
        Ids, gm, gds с тепловой обратной связью.

        gm, gds масштабируются тем же factor, что и Ids.

        Returns:
            (ids_a, gm_s, gds_s).
        """
        ids_iso = float(ids_model.ids(vgs_v, vds_v))
        gm_iso = float(ids_model.gm(vgs_v, vds_v))
        gds_iso = float(ids_model.gds(vgs_v, vds_v))
        factor = self.ids_factor(delta_t_k)
        return ids_iso * factor, gm_iso * factor, gds_iso * factor

    def rc_elements(self) -> tuple[float, float]:
        """Пара (Rth, Cth) для SPICE."""
        return self.rth, self.cth

    def netlist_thermal_subckt(self, name: str = "THERMAL_RC") -> str:
        """
        SPICE-subckt тепловой RC-подцепи.

        Узлы: pd — мощность (Вт), tj — температура узла, ta — ambient.
        Поддерживается одно-RC и многополюсный Foster (через цепочку
        промежуточных узлов с параллельными RC-секциями к ambient).
        """
        if self.params.foster is not None and self.params.foster.n_sections > 1:
            return self._netlist_foster(name)
        rth, cth = self.rc_elements()
        lines = [
            f"* Thermal RC: Rth={rth:.4g} K/W, Cth={cth:.4e} J/K",
            f".subckt {name} pd tj ta",
            f"Rth tj ta {rth:.6e}",
            f"Cth tj ta {cth:.6e}",
            f"Bdt tj ta I=V(pd)/{rth:.6e} - V(tj,ta)/{rth:.6e}",
            "* Ids feedback: multiply intrinsic Ids by (1 - alpha*(V(tj)-V(ta)))",
            ".ends",
        ]
        return "\n".join(lines)

    def _netlist_foster(self, name: str) -> str:
        """SPICE-subckt многополюсной Foster-сети.

        Для каждой секции (R_i, C_i) — параллельная RC к ambient, питающаяся
        током Pdiss, в результате tj суммирует все ΔT_i."""
        assert self.params.foster is not None
        f = self.params.foster
        sections = f.sections
        lines = [
            f"* Foster thermal network with {f.n_sections} sections, "
            f"Rth_total={f.rth_total_k_per_w:.4g} K/W, "
            f"tau_eff={f.tau_effective_s*1e6:.2f} us",
            f".subckt {name} pd tj ta",
            "* Each section has its own intermediate node t_i;",
            "* tj = ta + sum(V(t_i, ta))",
        ]
        # Build a chain: t1 — t2 — t3 — tj, каждая секция параллельный RC между
        # промежуточным узлом и предыдущим (cauer-like). Здесь делаем каноническую
        # параллельную форму: ток источник Pdiss/Rth_total попадает в узел tj через
        # суммирование Δt_i. Используем поведенческие источники.
        lines.append(f"Bp pd 0 I=V(pd)")  # текущий источник, информационный
        prev = "ta"
        for i, s in enumerate(sections, start=1):
            node = f"t{i}"
            r = s.r_k_per_w
            c = s.c_j_per_k
            lines.append(f"* Section {i}: R={r:.4g} K/W, C={c:.4e} J/K, tau={s.tau_s*1e6:.3g} us")
            # Источник тока, переносящий V(pd) через секцию i: I = V(pd)*R_i/Rth_total
            # упрощённо: источник тока Bi_i = V(pd)/r делится между R_i и C_i,
            # давая ΔT_i на узле node относительно ta.
            lines.append(f"Bi_{i} {node} {prev} I=V(pd)/{f.rth_total_k_per_w:.6e}*{r:.6e}")
            lines.append(f"R_{i} {node} {prev} {r:.6e}")
            lines.append(f"C_{i} {node} {prev} {c:.6e}")
            prev = node
        # tj = последний узел (накопленный перепад)
        lines.append(f"Etj tj ta {prev} ta 1.0")
        lines.append("* Ids feedback: multiply intrinsic Ids by (1 - alpha*(V(tj)-V(ta)))")
        lines.append(".ends")
        return "\n".join(lines)

    def to_dataframe_summary(self, pdiss_w: float = 0.8) -> pd.DataFrame:
        """Сводка параметров для отчёта."""
        dt_ss = self.delta_t_steady(pdiss_w)
        return pd.DataFrame(
            [
                {"parameter": "Rth_K_per_W", "value": self.rth},
                {"parameter": "Cth_uJ_per_K", "value": self.cth * 1e6},
                {"parameter": "tau_us", "value": self.tau * 1e6},
                {"parameter": "alpha_per_K", "value": self.params.alpha_per_k},
                {"parameter": "deltaT_ss_K_at_P", "value": dt_ss},
                {"parameter": "ids_factor_ss", "value": self.ids_factor(dt_ss)},
            ]
        )


def thermal_from_fit(
    fit: ThermalFitResult,
    *,
    t_ambient_k: float = 300.0,
) -> ThermalSubcircuit:
    """Построить подцепь из результата экстракции (шаг 1.6)."""
    alpha = fit.alpha_per_k if fit.alpha_per_k is not None else 0.008
    return ThermalSubcircuit(
        ThermalModelParams(
            thermal=fit.params,
            alpha_per_k=alpha,
            t_ambient_k=t_ambient_k,
        )
    )


def thermal_from_foster(
    foster: FosterThermalParams,
    *,
    alpha_per_k: float = 0.008,
    t_ambient_k: float = 300.0,
    ids_floor: float = 0.1,
) -> ThermalSubcircuit:
    """Построить ThermalSubcircuit из FosterThermalParams (N≥1 секций)."""
    legacy = ThermalParams(
        rth_k_per_w=foster.rth_total_k_per_w,
        cth_j_per_k=foster.cth_effective_j_per_k,
    )
    return ThermalSubcircuit(
        ThermalModelParams(
            thermal=legacy,
            foster=foster,
            alpha_per_k=alpha_per_k,
            t_ambient_k=t_ambient_k,
            ids_floor=ids_floor,
        )
    )


def default_gan_4x25_thermal() -> ThermalSubcircuit:
    """Эталонная тепловая модель GaN 4×25 µm (одно-RC, legacy)."""
    return ThermalSubcircuit(
        ThermalModelParams(
            thermal=ThermalParams(rth_k_per_w=8.5, cth_j_per_k=2.0e-7),
            alpha_per_k=0.008,
        )
    )


def default_gan_4x25_foster_thermal() -> ThermalSubcircuit:
    """
    Эталонная Foster-3 тепловая модель GaN 4×25 µm.

    Секции:
        chip:      R=4.0 K/W, τ=1 µs   (тонкая GaN/AlGaN)
        substrate: R=3.5 K/W, τ=80 µs  (SiC подложка)
        package:   R=1.0 K/W, τ=4 ms   (медный фланец)
    """
    foster = FosterThermalParams.from_arrays(
        r_array_k_per_w=[4.0, 3.5, 1.0],
        c_array_j_per_k=[
            1e-6 / 4.0,   # τ/R = 1 µs / 4 K·W⁻¹ = 0.25 µJ/K
            80e-6 / 3.5,  # 80 µs / 3.5 K·W⁻¹ ≈ 22.9 µJ/K
            4e-3 / 1.0,   # 4 ms  / 1.0 K·W⁻¹ = 4 mJ/K
        ],
    )
    return thermal_from_foster(foster)
