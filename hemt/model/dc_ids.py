"""
Статическая модель тока стока Ids(Vgs, Vds, T).

Шаг 2.2 (раздел 3.2). Расширенная физическая модель:

* **Subthreshold** через softplus-формулировку Vgse_eff = n·V_T · ln(1 + exp(Vov/(n·V_T))),
  что даёт строгий exp-хвост ниже порога и линейный режим выше.
* **DIBL** (Drain-Induced Barrier Lowering): Vth_eff = Vth − η·Vds — снижение
  порога с ростом Vds, ключевой эффект для коротких каналов.
* **Температурная зависимость** Vth(T) = Vth_ref + Kt·(T − T_ref) и Idss(T)
  через мобильность μ(T) ∝ T^(−ζ).
* **Mobility degradation** Vgse → Vgse / (1 + θ·Vgse) — насыщение крутизны
  при больших Vgs (gm-roll-off).
* **Velocity saturation** через Esat·L: V_knee = Esat · L_g; форма
  f_d = tanh(Vds/V_knee) сохраняется (гладкая, корректные асимптоты).
* **Soft breakdown** при Vds > V_br: экспоненциальный рост Igd-подобной
  компоненты, моделирующей avalanche multiplication.
* **Channel transit delay** τ_ch для СВЧ.

Все добавки имеют физически осмысленные дефолты, дающие сводимость к
прежней (упрощённой) модели при выключенных эффектах.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from hemt.model.topology import HEMTTopology

__all__ = [
    "IdsParams",
    "DcOperatingPoint",
    "IdsModel",
    "ids_dc",
    "gm_dc",
    "gds_dc",
    "gm_with_channel_delay",
    "ids_params_from_topology",
    "default_gan_4x25_ids",
    "vth_effective",
    "thermal_voltage",
]


KB_J_PER_K = 1.380649e-23
Q_C = 1.602176634e-19


@dataclass(frozen=True)
class IdsParams:
    """
    Параметры расширенной DC-модели тока стока.

    Attributes:
        vth_v: Пороговое напряжение при ``T_ref_k``, В.
        idss_a: Ток насыщения при сильном смещении, А (при ``T_ref_k``).
        vgs_scale_v: Масштаб приведения для линейного участка (≈ V_GS,knee), В.
        vknee_v: Напряжение «колена» Vds_sat = Esat·Lg (для tanh), В.
        vsoft_v: Гладкость порога (legacy; используется как пол для Vt).
        lambda_vds: Модуляция длины канала, 1/В (channel-length modulation).
        tau_ch_s: Задержка канала (transit time) для СВЧ, с.
        n_sub: Идеальный фактор подпороговой ветви (≥ 1; 1 — идеальный канал).
        dibl_eta: Коэф. DIBL: ΔVth = −η·Vds (≥0; 0 — без DIBL).
        kt_v_per_k: Температурный коэф. Vth, В/К (типично −5e-4 для GaN).
        t_ref_k: Опорная температура, К.
        mu_temp_exponent: Показатель μ(T) ∝ T^(−ζ); типично 1.5 для GaN.
        theta_mob: Коэф. деградации подвижности при сильном Vgs, 1/В.
        vbr_v: Soft breakdown threshold (Vds), В; ``np.inf`` — нет breakdown.
        breakdown_alpha: Скорость экспоненциального роста после Vbr, 1/В.
    """

    vth_v: float
    idss_a: float
    vgs_scale_v: float = 0.55
    vknee_v: float = 2.5
    vsoft_v: float = 0.08
    lambda_vds: float = 0.015
    tau_ch_s: float = 2.5e-12
    # --- расширения (новизна 4) ---
    n_sub: float = 1.3
    dibl_eta: float = 0.02
    kt_v_per_k: float = -5e-4
    t_ref_k: float = 300.0
    mu_temp_exponent: float = 1.5
    theta_mob: float = 0.05
    vbr_v: float = float("inf")
    breakdown_alpha: float = 0.5

    def __post_init__(self) -> None:
        if self.idss_a <= 0:
            raise ValueError("idss_a must be positive")
        if self.n_sub < 1.0:
            raise ValueError("n_sub must be ≥ 1 (ideality factor)")
        if self.dibl_eta < 0:
            raise ValueError("dibl_eta must be ≥ 0")
        if self.t_ref_k <= 0:
            raise ValueError("t_ref_k must be positive")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class DcOperatingPoint:
    """Результат расчёта в точке смещения."""

    vgs_v: float
    vds_v: float
    ids_a: float
    gm_s: float
    gds_s: float
    temperature_k: float = 300.0


def _as_array(x: float | np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=float)


def thermal_voltage(temperature_k: float) -> float:
    """V_T = kT/q, В."""
    return KB_J_PER_K * temperature_k / Q_C


def vth_effective(
    vds: float | np.ndarray,
    params: IdsParams,
    temperature_k: float = 300.0,
) -> np.ndarray:
    """
    Эффективное пороговое напряжение с учётом температуры и DIBL.

    V_th_eff(V_ds, T) = V_th(T_ref) + Kt·(T − T_ref) − η·V_ds
    """
    vds_a = _as_array(vds)
    vth_t = params.vth_v + params.kt_v_per_k * (temperature_k - params.t_ref_k)
    return vth_t - params.dibl_eta * np.maximum(vds_a, 0.0)


def _vov_softplus(
    vov: np.ndarray,
    n_sub: float,
    v_t: float,
    vsoft_v: float,
) -> np.ndarray:
    """
    Эффективный overdrive Vov_eff через softplus с подпороговой ветвью.

    V_eff = n·V_T · ln(1 + exp(V_ov/(n·V_T))),
    с заменой scale = max(n·V_T, vsoft_v) для устойчивости при низких T.
    """
    scale = max(n_sub * v_t, vsoft_v, 1e-3)
    arg = vov / scale
    # numerically stable softplus
    return scale * np.where(arg > 0, arg + np.log1p(np.exp(-arg)), np.log1p(np.exp(arg)))


def _vov_softplus_dvg(
    vov: np.ndarray,
    n_sub: float,
    v_t: float,
    vsoft_v: float,
) -> np.ndarray:
    """∂V_eff/∂V_g = sigmoid(V_ov / scale)."""
    scale = max(n_sub * v_t, vsoft_v, 1e-3)
    arg = vov / scale
    return np.where(arg >= 0, 1.0 / (1.0 + np.exp(-arg)), np.exp(arg) / (1.0 + np.exp(arg)))


def _gate_factor(vov_eff: np.ndarray, vgs_scale: float, theta_mob: float) -> np.ndarray:
    """
    Линейный участок насыщения с подавлением подвижности.

    f_g = u / (1 + u + θ·u·V_eff),   u = V_eff / V_scale.
    """
    u = vov_eff / vgs_scale
    rolloff = 1.0 + u + theta_mob * vov_eff
    return u / rolloff


def _gate_factor_dvg(
    vov_eff: np.ndarray,
    dvov_dvg: np.ndarray,
    vgs_scale: float,
    theta_mob: float,
) -> np.ndarray:
    """∂f_g/∂V_g."""
    u = vov_eff / vgs_scale
    den = 1.0 + u + theta_mob * vov_eff
    # df_g / dV_eff = (1/Vscale)·(den − u·(1/Vscale + θ·Vscale)) / den² 
    # Проще: f_g = u/den, du/dVov = 1/Vscale, dden/dVov = 1/Vscale + θ
    du = 1.0 / vgs_scale
    dden = 1.0 / vgs_scale + theta_mob
    df_dvov = (du * den - u * dden) / (den * den)
    return df_dvov * dvov_dvg


def _vds_pos(vds: np.ndarray) -> np.ndarray:
    return 0.5 * (vds + np.sqrt(vds * vds + 1e-18))


def _drain_factor(vds_pos: np.ndarray, vknee_v: float) -> np.ndarray:
    return np.tanh(vds_pos / vknee_v)


def _drain_factor_dvd(vds_pos: np.ndarray, vknee_v: float) -> np.ndarray:
    th = np.tanh(vds_pos / vknee_v)
    return (1.0 - th * th) / vknee_v


def _breakdown_factor(vds_pos: np.ndarray, vbr_v: float, alpha: float) -> np.ndarray:
    """
    Soft-breakdown множитель: 1 + exp(α·(V_ds − V_br)) для V_ds > V_br.

    Гладкая версия:  br = log(1 + exp(α·(Vds − Vbr))) / α  → Vbr_residual.
    Для гладкости умножаем на (1 + exp(...)) с α внутри.
    """
    if not np.isfinite(vbr_v):
        return np.ones_like(vds_pos)
    arg = alpha * (vds_pos - vbr_v)
    # 1 + softplus(arg) = 1 + log(1+exp(arg)) — гладко переходит из ~1 в линейный рост
    sp = np.where(arg > 0, arg + np.log1p(np.exp(-arg)), np.log1p(np.exp(arg)))
    return 1.0 + sp


def _breakdown_factor_dvd(
    vds_pos: np.ndarray, vbr_v: float, alpha: float
) -> np.ndarray:
    if not np.isfinite(vbr_v):
        return np.zeros_like(vds_pos)
    arg = alpha * (vds_pos - vbr_v)
    sig = np.where(arg >= 0, 1.0 / (1.0 + np.exp(-arg)), np.exp(arg) / (1.0 + np.exp(arg)))
    return alpha * sig


def _temperature_scaling(
    params: IdsParams, temperature_k: float
) -> float:
    """Idss(T) ≈ Idss(T_ref) · (T_ref/T)^ζ."""
    if temperature_k <= 0:
        raise ValueError("temperature_k must be positive")
    return float((params.t_ref_k / temperature_k) ** params.mu_temp_exponent)


def ids_dc(
    vgs: float | np.ndarray,
    vds: float | np.ndarray,
    params: IdsParams,
    temperature_k: float = 300.0,
) -> np.ndarray:
    """
    Статический ток стока Ids(Vgs, Vds, T).

    Args:
        vgs: Напряжение затвор–исток, В.
        vds: Напряжение сток–исток, В.
        params: Параметры модели.
        temperature_k: Температура, К (default 300 K).

    Returns:
        Ids, А.
    """
    vgs_a = _as_array(vgs)
    vds_a = _as_array(vds)
    vth_eff = vth_effective(vds_a, params, temperature_k)
    vov = vgs_a - vth_eff
    v_t = thermal_voltage(temperature_k)
    vov_eff = _vov_softplus(vov, params.n_sub, v_t, params.vsoft_v)

    fg = _gate_factor(vov_eff, params.vgs_scale_v, params.theta_mob)
    vds_pos = _vds_pos(vds_a)
    fd = _drain_factor(vds_pos, params.vknee_v)
    clm = 1.0 + params.lambda_vds * vds_pos
    br = _breakdown_factor(vds_pos, params.vbr_v, params.breakdown_alpha)
    idss_t = params.idss_a * _temperature_scaling(params, temperature_k)
    return idss_t * fg * fd * clm * br


def gm_dc(
    vgs: float | np.ndarray,
    vds: float | np.ndarray,
    params: IdsParams,
    temperature_k: float = 300.0,
) -> np.ndarray:
    """Крутизна gm = ∂Ids/∂Vgs, См."""
    vgs_a = _as_array(vgs)
    vds_a = _as_array(vds)
    vth_eff = vth_effective(vds_a, params, temperature_k)
    vov = vgs_a - vth_eff
    v_t = thermal_voltage(temperature_k)
    vov_eff = _vov_softplus(vov, params.n_sub, v_t, params.vsoft_v)
    dvov = _vov_softplus_dvg(vov, params.n_sub, v_t, params.vsoft_v)
    dfg = _gate_factor_dvg(vov_eff, dvov, params.vgs_scale_v, params.theta_mob)
    vds_pos = _vds_pos(vds_a)
    fd = _drain_factor(vds_pos, params.vknee_v)
    clm = 1.0 + params.lambda_vds * vds_pos
    br = _breakdown_factor(vds_pos, params.vbr_v, params.breakdown_alpha)
    idss_t = params.idss_a * _temperature_scaling(params, temperature_k)
    return idss_t * dfg * fd * clm * br


def gds_dc(
    vgs: float | np.ndarray,
    vds: float | np.ndarray,
    params: IdsParams,
    temperature_k: float = 300.0,
) -> np.ndarray:
    """Выходная проводимость gds = ∂Ids/∂Vds, См (с учётом DIBL и breakdown)."""
    vgs_a = _as_array(vgs)
    vds_a = _as_array(vds)
    vth_eff = vth_effective(vds_a, params, temperature_k)
    vov = vgs_a - vth_eff
    v_t = thermal_voltage(temperature_k)
    vov_eff = _vov_softplus(vov, params.n_sub, v_t, params.vsoft_v)
    dvov = _vov_softplus_dvg(vov, params.n_sub, v_t, params.vsoft_v)

    fg = _gate_factor(vov_eff, params.vgs_scale_v, params.theta_mob)
    # dV_th_eff/dV_d = -dibl_eta (для V_d > 0); → dV_ov/dV_d = +dibl_eta
    dvov_dvd_via_dibl = params.dibl_eta * np.where(vds_a > 0, 1.0, 0.0)
    dfg_dvd = _gate_factor_dvg(
        vov_eff, dvov * dvov_dvd_via_dibl, params.vgs_scale_v, params.theta_mob
    )

    vds_pos = _vds_pos(vds_a)
    fd = _drain_factor(vds_pos, params.vknee_v)
    dfd = _drain_factor_dvd(vds_pos, params.vknee_v)
    dvd_pos_dvd = 0.5 * (1.0 + vds_a / np.sqrt(vds_a * vds_a + 1e-18))
    clm = 1.0 + params.lambda_vds * vds_pos
    dclm = params.lambda_vds * dvd_pos_dvd
    br = _breakdown_factor(vds_pos, params.vbr_v, params.breakdown_alpha)
    dbr = _breakdown_factor_dvd(vds_pos, params.vbr_v, params.breakdown_alpha) * dvd_pos_dvd
    idss_t = params.idss_a * _temperature_scaling(params, temperature_k)
    return idss_t * (
        dfg_dvd * fd * clm * br
        + fg * (dfd * dvd_pos_dvd) * clm * br
        + fg * fd * dclm * br
        + fg * fd * clm * dbr
    )


def gm_with_channel_delay(
    gm: float | np.ndarray,
    freq_hz: float | np.ndarray,
    tau_ch_s: float,
) -> np.ndarray:
    """
    Крутизна с учётом задержки канала для СВЧ.

    gm_rf(ω) = gm · exp(−jωτ_ch) / (1 + jωτ_ch).
    """
    omega = 2.0 * np.pi * _as_array(freq_hz)
    denom = 1.0 + 1j * omega * tau_ch_s
    return _as_array(gm) * np.exp(-1j * omega * tau_ch_s) / denom


class IdsModel:
    """
    Обёртка над расширенной DC-моделью Ids.

    Example:
        >>> model = default_gan_4x25_ids()
        >>> op = model.evaluate(-0.5, 4.0)
        >>> op.ids_a > 0
        True
    """

    def __init__(self, params: IdsParams) -> None:
        self.params = params

    def ids(
        self,
        vgs: float | np.ndarray,
        vds: float | np.ndarray,
        temperature_k: float = 300.0,
    ) -> np.ndarray:
        return ids_dc(vgs, vds, self.params, temperature_k)

    def gm(
        self,
        vgs: float | np.ndarray,
        vds: float | np.ndarray,
        temperature_k: float = 300.0,
    ) -> np.ndarray:
        return gm_dc(vgs, vds, self.params, temperature_k)

    def gds(
        self,
        vgs: float | np.ndarray,
        vds: float | np.ndarray,
        temperature_k: float = 300.0,
    ) -> np.ndarray:
        return gds_dc(vgs, vds, self.params, temperature_k)

    def evaluate(
        self,
        vgs: float,
        vds: float,
        temperature_k: float = 300.0,
    ) -> DcOperatingPoint:
        return DcOperatingPoint(
            vgs_v=vgs,
            vds_v=vds,
            ids_a=float(self.ids(vgs, vds, temperature_k)),
            gm_s=float(self.gm(vgs, vds, temperature_k)),
            gds_s=float(self.gds(vgs, vds, temperature_k)),
            temperature_k=temperature_k,
        )

    def gm_rf(
        self,
        vgs: float,
        vds: float,
        freq_hz: float | np.ndarray,
        temperature_k: float = 300.0,
    ) -> np.ndarray:
        gm0 = float(self.gm(vgs, vds, temperature_k))
        return gm_with_channel_delay(gm0, freq_hz, self.params.tau_ch_s)

    def sweep_vgs(
        self,
        vgs_v: np.ndarray,
        vds_v: float,
        temperature_k: float = 300.0,
    ) -> pd.DataFrame:
        vgs = np.asarray(vgs_v, dtype=float)
        return pd.DataFrame(
            {
                "vgs_v": vgs,
                "vds_v": vds_v,
                "ids_a": self.ids(vgs, vds_v, temperature_k),
                "gm_s": self.gm(vgs, vds_v, temperature_k),
                "gds_s": self.gds(vgs, vds_v, temperature_k),
                "temperature_k": temperature_k,
            }
        )

    def sweep_vds(
        self,
        vds_v: np.ndarray,
        vgs_v: float,
        temperature_k: float = 300.0,
    ) -> pd.DataFrame:
        vds = np.asarray(vds_v, dtype=float)
        return pd.DataFrame(
            {
                "vgs_v": vgs_v,
                "vds_v": vds,
                "ids_a": self.ids(vgs_v, vds, temperature_k),
                "gm_s": self.gm(vgs_v, vds, temperature_k),
                "gds_s": self.gds(vgs_v, vds, temperature_k),
                "temperature_k": temperature_k,
            }
        )


def ids_params_from_topology(
    topo: HEMTTopology,
    *,
    idss_per_mm_a: float = 2.5,
    vgs_scale_v: float = 0.55,
    vknee_v: float = 2.5,
    lambda_vds: float = 0.015,
    tau_ch_s: float = 2.5e-12,
    n_sub: float = 1.3,
    dibl_eta: float = 0.02,
    kt_v_per_k: float = -5e-4,
    theta_mob: float = 0.05,
    vbr_v: float | None = None,
) -> IdsParams:
    """
    Параметры Ids из топологии (Vth, суммарная ширина затвора).

    Idss масштабируется по ширине: Idss = idss_per_mm · W_mm.
    """
    width_mm = topo.total_width_um * 1e-3
    return IdsParams(
        vth_v=topo.vth_v,
        idss_a=idss_per_mm_a * width_mm,
        vgs_scale_v=vgs_scale_v,
        vknee_v=vknee_v,
        lambda_vds=lambda_vds,
        tau_ch_s=tau_ch_s,
        n_sub=n_sub,
        dibl_eta=dibl_eta,
        kt_v_per_k=kt_v_per_k,
        theta_mob=theta_mob,
        vbr_v=vbr_v if vbr_v is not None else float("inf"),
    )


def default_gan_4x25_ids() -> IdsModel:
    """Эталонная модель Ids для GaN 4×25 µm (W = 100 µm)."""
    from hemt.model.topology import default_gan_4x25_topology

    topo = default_gan_4x25_topology()
    return IdsModel(ids_params_from_topology(topo, vbr_v=120.0))
