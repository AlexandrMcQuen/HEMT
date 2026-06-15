"""
Синтетические тепловые данные для тестов шага 1.6.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hemt.core.thermal_params import ThermalParams

__all__ = [
    "thermal_delta_t",
    "id_with_self_heating",
    "build_synthetic_thermal_transient",
    "build_synthetic_pulsed_iv_thermal",
]


def thermal_delta_t(
    time_s: np.ndarray,
    power_w: float,
    rth_k_per_w: float,
    cth_j_per_k: float,
) -> np.ndarray:
    """
    Переходная температура RC-подцепи.

    ΔT(t) = P · Rth · (1 − exp(−t / (Rth·Cth)))
    """
    tau = rth_k_per_w * cth_j_per_k
    return power_w * rth_k_per_w * (1.0 - np.exp(-time_s / tau))


def id_with_self_heating(
    id_isothermal_a: float,
    delta_t_c: np.ndarray,
    alpha_per_k: float = 0.008,
) -> np.ndarray:
    """
    Ток стока с учётом температурного коэффициента.

    Id = Id_iso · (1 − alpha · ΔT)
    """
    return id_isothermal_a * (1.0 - alpha_per_k * delta_t_c)


def build_synthetic_thermal_transient(
    thermal: ThermalParams,
    power_w: float,
    time_s: np.ndarray | None = None,
) -> pd.DataFrame:
    """Синтетика ИК-переходного процесса."""
    if time_s is None:
        time_s = np.linspace(0, 5 * thermal.tau_s, 40)
    dt = thermal_delta_t(time_s, power_w, thermal.rth_k_per_w, thermal.cth_j_per_k)
    return pd.DataFrame({"time_s": time_s, "delta_t_c": dt, "power_w": power_w})


def build_synthetic_pulsed_iv_thermal(
    thermal: ThermalParams,
    pulse_widths_s: np.ndarray,
    vds_v: float,
    id_isothermal_a: float,
    vgs_v: float = -0.5,
    alpha_per_k: float = 0.008,
) -> pd.DataFrame:
    """Pulsed I-V с саморазогревом (электрический метод)."""
    power = vds_v * id_isothermal_a
    dt = thermal_delta_t(
        pulse_widths_s, power, thermal.rth_k_per_w, thermal.cth_j_per_k
    )
    id_a = id_with_self_heating(id_isothermal_a, dt, alpha_per_k)
    return pd.DataFrame(
        {
            "pulse_width_s": pulse_widths_s,
            "vgs_v": vgs_v,
            "vds_v": vds_v,
            "id_a": id_a,
            "id_isothermal_a": id_isothermal_a,
            "delta_t_c": dt,
        }
    )
