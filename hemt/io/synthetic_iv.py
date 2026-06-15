"""
Синтетические pulsed I-V и gm(t) для тестов экстракции ловушек.

Шаг 1.5.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hemt.extraction.traps import TrapParams, trap_time_constant

__all__ = [
    "PulsedIVSyntheticConfig",
    "build_synthetic_pulsed_iv",
    "build_synthetic_gm_transient",
]


@dataclass(frozen=True)
class PulsedIVSyntheticConfig:
    """Параметры генерации синтетики pulsed I-V."""

    trap: TrapParams
    temperature_k: float = 300.0
    tau_s: float | None = None
    gm_max_s: float = 0.25
    gm_min_s: float = 0.18
    vgs_v: float = -0.5
    vds_v: float = 4.0
    id_max_a: float = 0.25


def gm_dispersion_model(
    pulse_width_s: np.ndarray,
    gm_max: float,
    gm_min: float,
    tau_s: float,
) -> np.ndarray:
    """
    Дисперсия gm из-за ловушек при увеличении длительности импульса.

    gm(t) = gm_min + (gm_max - gm_min) * exp(-t / tau_fill)
    При коротком импульсе ловушки не успевают заполниться → gm → gm_max.
    """
    return gm_min + (gm_max - gm_min) * np.exp(-pulse_width_s / tau_s)


def build_synthetic_pulsed_iv(
    pulse_widths_s: np.ndarray,
    config: PulsedIVSyntheticConfig,
) -> pd.DataFrame:
    """
    Создать DataFrame pulsed I-V с дисперсией gm.

    Id ≈ gm * (Vgs - Vth_eff) — упрощённая линейная модель в точке смещения.
    """
    tau = (
        config.tau_s
        if config.tau_s is not None
        else trap_time_constant(
            config.trap.ec_ev,
            config.trap.nt_m3,
            config.trap.sigma_m2,
            config.temperature_k,
        )
    )
    gm = gm_dispersion_model(
        pulse_widths_s,
        config.gm_max_s,
        config.gm_min_s,
        tau,
    )
    vth_eff = -1.0
    id_a = gm * max(config.vgs_v - vth_eff, 0.05)
    rows = []
    for t, g, i_d in zip(pulse_widths_s, gm, id_a):
        rows.append(
            {
                "pulse_width_s": float(t),
                "vgs_v": config.vgs_v,
                "vds_v": config.vds_v,
                "id_a": float(i_d),
                "gm_s": float(g),
            }
        )
    return pd.DataFrame(rows)


def build_synthetic_gm_transient(
    time_s: np.ndarray,
    gm_initial: float,
    gm_final: float,
    tau_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Переходный процесс gm(t) после смены смещения.

    gm(t) = gm_final + (gm_initial - gm_final) * exp(-t / tau).
    """
    gm_t = gm_final + (gm_initial - gm_final) * np.exp(-time_s / tau_s)
    return time_s, gm_t
