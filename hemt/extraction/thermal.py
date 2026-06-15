"""
Идентификация тепловой подцепи Rth, Cth.

Шаг 1.6 (раздел 2.6):
    - электрический метод (pulsed I-V);
    - данные ИК-термографии (переходный ΔT или стационар).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from hemt.core.thermal_params import ThermalParams

__all__ = [
    "ThermalFitResult",
    "thermal_delta_t_model",
    "fit_thermal_rc_transient",
    "extract_thermal_from_pulsed_iv",
    "extract_thermal_from_ir",
    "extract_thermal_combined",
]


@dataclass
class ThermalFitResult:
    """Результат экстракции тепловых параметров."""

    params: ThermalParams
    rmse: float
    method: str
    alpha_per_k: float | None = None

    def to_dict(self) -> dict:
        return {
            "params": self.params.to_dict(),
            "rmse": self.rmse,
            "method": self.method,
            "alpha_per_k": self.alpha_per_k,
        }


def thermal_delta_t_model(
    time_s: np.ndarray,
    power_w: float,
    rth: float,
    tau: float,
) -> np.ndarray:
    """ΔT(t) = P · Rth · (1 − exp(−t/τ)), Cth = τ/Rth."""
    return power_w * rth * (1.0 - np.exp(-time_s / tau))


def fit_thermal_rc_transient(
    time_s: np.ndarray,
    delta_t_c: np.ndarray,
    power_w: float,
) -> ThermalFitResult:
    """
    Подгонка Rth и Cth по переходному ΔT(t) при постоянной мощности.

    Args:
        time_s: Время, с.
        delta_t_c: Приращение температуры, °C.
        power_w: Рассеиваемая мощность, Вт.

    Returns:
        ThermalFitResult.
    """
    t = np.asarray(time_s, dtype=float)
    dt = np.asarray(delta_t_c, dtype=float)
    if len(t) < 3:
        raise ValueError("need >= 3 points for thermal RC fit")
    if power_w <= 0:
        raise ValueError("power_w must be positive")

    dt_ss = float(np.max(dt))
    rth0 = max(dt_ss / power_w, 1.0)
    tau0 = max(float(t[len(t) // 2]), 1e-6)

    def model(t_arr, rth, tau):
        return thermal_delta_t_model(t_arr, power_w, rth, tau)

    popt, _ = curve_fit(
        model,
        t,
        dt,
        p0=(rth0, tau0),
        bounds=([0, 1e-9], [np.inf, np.inf]),
        maxfev=10000,
    )
    rth, tau = float(popt[0]), float(popt[1])
    cth = tau / rth if rth > 0 else 0.0
    fit = model(t, rth, tau)
    rmse = float(np.sqrt(np.mean((fit - dt) ** 2)))
    return ThermalFitResult(
        params=ThermalParams(rth_k_per_w=rth, cth_j_per_k=cth),
        rmse=rmse,
        method="ir_transient",
    )



def extract_thermal_from_pulsed_iv(
    pulsed_iv: pd.DataFrame,
    alpha_per_k: float = 0.008,
) -> ThermalFitResult:
    """
    Электрический метод: Rth, Cth из зависимости Id от длительности импульса.

    Требует столбцы: pulse_width_s, id_a, vds_v и id_isothermal_a
    (или используется Id при минимальном pulse_width).

    Модель:
        (Id_iso − Id) / Id_iso = alpha · P · Rth · (1 − exp(−t/τ))
    """
    required = {"pulse_width_s", "id_a", "vds_v"}
    missing = required - set(pulsed_iv.columns)
    if missing:
        raise ValueError(f"pulsed_iv missing columns: {missing}")

    t = pulsed_iv["pulse_width_s"].to_numpy(dtype=float)
    id_a = pulsed_iv["id_a"].to_numpy(dtype=float)
    vds = float(pulsed_iv["vds_v"].iloc[0])

    if "id_isothermal_a" in pulsed_iv.columns:
        id_iso = float(pulsed_iv["id_isothermal_a"].iloc[0])
    else:
        id_iso = float(id_a[np.argmin(t)])

    if id_iso <= 0:
        raise ValueError("id_isothermal must be positive")

    power = vds * id_iso
    y = (id_iso - id_a) / id_iso
    scale = alpha_per_k * power
    if scale <= 0:
        raise ValueError("invalid scale for thermal extraction")

    y_target = y / scale
    dt_ss = float(np.max(y_target))
    rth0 = max(dt_ss, 1.0)
    tau0 = max(float(np.median(t[t > 0])), 1e-6)

    popt, _ = curve_fit(
        lambda t_arr, rth, tau: rth * (1.0 - np.exp(-t_arr / tau)),
        t,
        y_target,
        p0=(rth0, tau0),
        bounds=([0, 1e-9], [np.inf, np.inf]),
        maxfev=10000,
    )
    rth, tau = float(popt[0]), float(popt[1])
    cth = tau / rth if rth > 0 else 0.0
    fit_y = scale * rth * (1.0 - np.exp(-t / tau))
    rmse = float(np.sqrt(np.mean((fit_y - y) ** 2)))

    return ThermalFitResult(
        params=ThermalParams(rth_k_per_w=rth, cth_j_per_k=cth),
        rmse=rmse,
        method="pulsed_iv",
        alpha_per_k=alpha_per_k,
    )


def extract_thermal_from_ir(
    ir_data: pd.DataFrame,
) -> ThermalFitResult:
    """
    Извлечение Rth, Cth из ИК-термографии.

    Если time_s ≈ 0 для всех точек — стационар: Rth = ΔT / P.
    Иначе — подгонка RC-переходного процесса.
    """
    if len(ir_data) < 1:
        raise ValueError("ir_data is empty")

    power = float(ir_data["power_w"].iloc[0])
    if power <= 0:
        raise ValueError("power_w must be positive")

    t = ir_data["time_s"].to_numpy(dtype=float)
    dt = ir_data["delta_t_c"].to_numpy(dtype=float)

    if np.all(t <= 1e-12) or len(ir_data) == 1:
        rth = float(dt[0] / power)
        return ThermalFitResult(
            params=ThermalParams(rth_k_per_w=rth, cth_j_per_k=0.0),
            rmse=0.0,
            method="ir_steady",
        )

    return fit_thermal_rc_transient(t, dt, power)


def extract_thermal_combined(
    pulsed_iv: pd.DataFrame | None = None,
    ir_data: pd.DataFrame | None = None,
    alpha_per_k: float = 0.008,
    weight_pulsed: float = 0.5,
) -> ThermalFitResult:
    """
    Комбинированная оценка Rth из pulsed IV и ИК-данных.

    Cth берётся из ИК-переходного процесса; Rth — взвешенное среднее.
    """
    if pulsed_iv is None and ir_data is None:
        raise ValueError("provide pulsed_iv and/or ir_data")

    rth_vals: list[float] = []
    cth_val: float | None = None
    rmse_vals: list[float] = []
    methods: list[str] = []

    if pulsed_iv is not None:
        res_p = extract_thermal_from_pulsed_iv(pulsed_iv, alpha_per_k=alpha_per_k)
        rth_vals.append(res_p.params.rth_k_per_w * weight_pulsed)
        rmse_vals.append(res_p.rmse)
        methods.append(res_p.method)
        if cth_val is None and res_p.params.cth_j_per_k > 0:
            cth_val = res_p.params.cth_j_per_k

    if ir_data is not None:
        res_i = extract_thermal_from_ir(ir_data)
        w = 1.0 - weight_pulsed if pulsed_iv is not None else 1.0
        rth_vals.append(res_i.params.rth_k_per_w * w)
        rmse_vals.append(res_i.rmse)
        methods.append(res_i.method)
        if res_i.params.cth_j_per_k > 0:
            cth_val = res_i.params.cth_j_per_k

    rth = float(sum(rth_vals))
    cth = cth_val if cth_val is not None else 0.0
    rmse = float(np.mean(rmse_vals)) if rmse_vals else 0.0

    return ThermalFitResult(
        params=ThermalParams(rth_k_per_w=rth, cth_j_per_k=cth),
        rmse=rmse,
        method="+".join(methods),
        alpha_per_k=alpha_per_k if pulsed_iv is not None else None,
    )
