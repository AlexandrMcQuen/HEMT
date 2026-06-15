"""
Резистивный смеситель на HEMT — тестовая МИС-ячейка (шаг 3.5).

Упрощённая модель: проводимость канала модулируется LO, IF — от RF.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from hemt.validation.metrics import dbm_to_w, w_to_dbm

__all__ = [
    "ResistiveMixerConfig",
    "MixerResult",
    "conductance_from_bias",
    "conversion_gain_linear",
    "conversion_gain_db",
    "simulate_resistive_mixer",
    "default_gan_25ghz_mixer",
    "perturb_mixer_config",
]


@dataclass(frozen=True)
class ResistiveMixerConfig:
    """Параметры резистивного FET-смесителя."""

    device_id: str = "gan_4x25"
    lo_power_dbm: float = 12.0
    lo_freq_ghz: float = 25.0
    rf_freq_ghz: float = 24.5
    rf_power_dbm: float = -8.0
    vgs_bias_v: float = -2.2
    vds_bias_v: float = 0.5
    if_load_ohm: float = 50.0
    g_on_s: float = 0.085
    g_off_s: float = 0.007
    isolation_lo_rf_db: float = 22.0
    isolation_lo_if_db: float = 28.0
    isolation_rf_if_db: float = 18.0

    @property
    def if_freq_ghz(self) -> float:
        return abs(self.lo_freq_ghz - self.rf_freq_ghz)

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass(frozen=True)
class MixerResult:
    """Результат расчёта смесителя."""

    config: ResistiveMixerConfig
    conversion_gain_db: float
    if_power_dbm: float
    lo_rf_isolation_db: float
    lo_if_isolation_db: float
    rf_if_isolation_db: float

    def to_dict(self) -> dict[str, float | str]:
        d = asdict(self)
        d["if_freq_ghz"] = self.config.if_freq_ghz
        return d


def conductance_from_bias(
    vgs_bias_v: float,
    *,
    vth_v: float = -2.8,
    g_max_s: float = 0.1,
    g_min_s: float = 0.005,
) -> tuple[float, float]:
    """
    Оценка g_on / g_off по смещению затвора (гладкая аппроксимация).

    Returns:
        (g_on, g_off) в Сименсах.
    """
    vgse = vgs_bias_v - vth_v
    on_frac = 0.5 * (1.0 + np.tanh(vgse / 0.35))
    g_on = g_min_s + on_frac * (g_max_s - g_min_s)
    g_off = g_min_s + (1.0 - on_frac) * 0.15 * (g_max_s - g_min_s)
    return float(g_on), float(g_off)


def conversion_gain_linear(cfg: ResistiveMixerConfig) -> float:
    """
    Линейный коэффициент передачи RF → IF (мощность).

    CG_lin ≈ (2/π)² · (Δg / (g_on + 1/R_L))² · η_LO.
    """
    delta_g = cfg.g_on_s - cfg.g_off_s
    g_eff = cfg.g_on_s + 1.0 / cfg.if_load_ohm
    lo_w = float(dbm_to_w(cfg.lo_power_dbm))
    lo_eff = min(1.0, lo_w / 0.02)
    cg_v = (2.0 / np.pi) * delta_g / g_eff * lo_eff
    return float(cg_v**2)


def conversion_gain_db(cfg: ResistiveMixerConfig) -> float:
    """Коэффициент передачи RF → IF, дБ (отрицательный = потери)."""
    return 10.0 * np.log10(max(conversion_gain_linear(cfg), 1e-30))


def simulate_resistive_mixer(cfg: ResistiveMixerConfig) -> MixerResult:
    """
    Расчёт IF-мощности и изоляций резистивного смесителя.

    IF_power = RF_power + CG_db; изоляции — из конфигурации (эталон измерений).
    """
    cg_db = conversion_gain_db(cfg)
    if_power = cfg.rf_power_dbm + cg_db
    return MixerResult(
        config=cfg,
        conversion_gain_db=cg_db,
        if_power_dbm=if_power,
        lo_rf_isolation_db=cfg.isolation_lo_rf_db,
        lo_if_isolation_db=cfg.isolation_lo_if_db,
        rf_if_isolation_db=cfg.isolation_rf_if_db,
    )


def default_gan_25ghz_mixer() -> ResistiveMixerConfig:
    """Эталонный резистивный смеситель 24.5 / 25 ГГц на GaN 4×25 µm."""
    g_on, g_off = conductance_from_bias(-2.2)
    return ResistiveMixerConfig(
        device_id="gan_4x25",
        lo_power_dbm=12.0,
        lo_freq_ghz=25.0,
        rf_freq_ghz=24.5,
        rf_power_dbm=-8.0,
        vgs_bias_v=-2.2,
        g_on_s=g_on,
        g_off_s=g_off,
    )


def perturb_mixer_config(
    cfg: ResistiveMixerConfig,
    *,
    g_on_scale: float = 1.02,
    lo_dbm_delta: float = 0.0,
) -> ResistiveMixerConfig:
    """Лёгкое возмущение модели для теста верификации."""
    d = cfg.to_dict()
    d["g_on_s"] = cfg.g_on_s * g_on_scale
    d["lo_power_dbm"] = cfg.lo_power_dbm + lo_dbm_delta
    return ResistiveMixerConfig(**d)
