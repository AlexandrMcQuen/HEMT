"""
Расширенная подгонка DC-модели по MVSG-HV измерениям (3 температуры).

Использует измерения при −20 °C, 25 °C и 100 °C из публичного датасета
MVSG-HV (doi:10.4231/D3086365H) для глобального восстановления параметров
расширенной модели ``hemt.model.dc_ids.IdsParams``:

* ``vth_v`` — пороговое напряжение при опорной температуре;
* ``idss_a`` — масштабный ток;
* ``vgs_scale_v``, ``vknee_v``, ``lambda_vds`` — гладкость канала;
* ``n_sub`` — идеальный фактор подпороговой ветви (Subthreshold Slope);
* ``dibl_eta`` — DIBL коэффициент ΔV_th = −η·V_ds;
* ``kt_v_per_k`` — температурный сдвиг порога;
* ``mu_temp_exponent`` — показатель ``μ(T) ∝ T^(−ζ)``.

Это даёт **сравнение нашей модели с эталонными измерениями** того же
прибора, для которого опубликованы параметры Verilog-A модели MVSG-HV;
полученный набор параметров может затем напрямую использоваться в SPICE
сабсхеме и AWR.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from hemt.io.mvsg_nanohub import (
    MVSG_NANOHUB_DOI,
    ensure_mvsg_nanohub_bundle,
    load_mvsg_hv_iv_vds,
    load_mvsg_hv_iv_vgs,
    mvsg_nanohub_available,
)
from hemt.model.dc_ids import IdsParams, ids_dc
from hemt.paths import project_root

__all__ = [
    "MvsgTemperatureExtractionResult",
    "extract_mvsg_hv_ids_temperature",
    "save_mvsg_temperature_extraction",
    "default_mvsg_temperature_output_dir",
]


@dataclass
class MvsgTemperatureExtractionResult:
    """Результат глобальной подгонки по 3 температурам."""

    doi: str
    temperatures_c: list[float]
    params: IdsParams
    fit_rmse_log10: float
    rmse_per_temperature: dict[float, float]
    n_points: int
    source_zip: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "doi": self.doi,
            "temperatures_c": list(self.temperatures_c),
            "ids_params": asdict(self.params),
            "fit_rmse_log10": self.fit_rmse_log10,
            "rmse_per_temperature": {str(k): float(v) for k, v in self.rmse_per_temperature.items()},
            "n_points": self.n_points,
            "source_zip": self.source_zip,
            "method": "global_temperature_fit_with_kt_dibl",
        }


def _load_temperature_dataset(
    temperatures_c: list[float],
    *,
    meas_root: Path | None = None,
    vds_levels: tuple[float, ...] = (-12, -10, -8, -6, -4, -2, 0, 2),
) -> pd.DataFrame:
    """Слить Id-Vgs и Id-Vds (положительные V_ds) для заданных температур."""
    frames: list[pd.DataFrame] = []
    for t in temperatures_c:
        iv_vgs = load_mvsg_hv_iv_vgs(temperature_c=t, root=meas_root)
        iv_vds = load_mvsg_hv_iv_vds(
            temperature_c=t, positive_vds=True, root=meas_root
        )
        iv_vds = iv_vds[iv_vds["vgs_v"].isin(vds_levels)]
        merged = pd.concat(
            [iv_vgs[["vgs_v", "vds_v", "id_a", "temperature_c"]],
             iv_vds[["vgs_v", "vds_v", "id_a", "temperature_c"]]],
            ignore_index=True,
        ).drop_duplicates(subset=["temperature_c", "vgs_v", "vds_v"])
        frames.append(merged)
    return pd.concat(frames, ignore_index=True)


def _build_params(x: np.ndarray, t_ref_k: float) -> IdsParams:
    return IdsParams(
        vth_v=float(x[0]),
        idss_a=float(x[1]),
        vgs_scale_v=float(x[2]),
        vknee_v=float(x[3]),
        vsoft_v=float(x[4]),
        lambda_vds=float(x[5]),
        n_sub=float(x[6]),
        dibl_eta=float(x[7]),
        kt_v_per_k=float(x[8]),
        mu_temp_exponent=float(x[9]),
        t_ref_k=t_ref_k,
        theta_mob=0.0,
        vbr_v=float("inf"),
    )


def _eval_log_residuals(
    p: IdsParams,
    vgs: np.ndarray,
    vds: np.ndarray,
    ids: np.ndarray,
    t_k: np.ndarray,
) -> np.ndarray:
    """log10-остатки I_d для всех точек; T-зависимое моделирование."""
    sim = np.empty_like(ids, dtype=float)
    for t_unique in np.unique(t_k):
        mask = t_k == t_unique
        sim[mask] = ids_dc(vgs[mask], vds[mask], p, temperature_k=float(t_unique))
    floor = max(1e-4, float(np.abs(ids).max()) * 1e-3)
    log_sim = np.log10(np.maximum(np.abs(sim), floor))
    log_meas = np.log10(np.maximum(np.abs(ids), floor))
    return log_sim - log_meas


def _objective_room(x: np.ndarray, vgs, vds, ids, t_k, t_ref_k):
    """fit на одной температуре (T = T_ref): без Kt и mu_exp."""
    p = _build_params(np.r_[x, 0.0, 1.5], t_ref_k)
    res = _eval_log_residuals(p, vgs, vds, ids, t_k)
    return float(np.mean(res ** 2))


def _objective_temperature_only(
    kt_mu: np.ndarray,
    base_x: np.ndarray,
    vgs, vds, ids, t_k, t_ref_k,
):
    """fit только Kt и mu_exp при фиксированных остальных."""
    x = np.r_[base_x, kt_mu]
    p = _build_params(x, t_ref_k)
    res = _eval_log_residuals(p, vgs, vds, ids, t_k)
    return float(np.mean(res ** 2))


def _objective_global(x: np.ndarray, vgs, vds, ids, t_k, t_ref_k):
    """Финальный совместный fit (10 переменных)."""
    p = _build_params(x, t_ref_k)
    res = _eval_log_residuals(p, vgs, vds, ids, t_k)
    return float(np.mean(res ** 2))


def extract_mvsg_hv_ids_temperature(
    *,
    temperatures_c: list[float] | None = None,
    meas_root: Path | None = None,
    t_ref_k: float = 298.15,  # 25 °C
) -> MvsgTemperatureExtractionResult:
    """
    Глобальная подгонка расширенной DC-модели по 3 температурам MVSG-HV.

    Параметры ``Kt`` (температурный сдвиг V_th) и ``μ_T`` (показатель
    температурной зависимости подвижности) восстанавливаются совместно
    с базовыми (V_th, I_dss, ...) из суммарного логарифмического fit'а.

    Args:
        temperatures_c: Список температур, по которым доступны измерения.
            По умолчанию [-20, 25, 100].
        meas_root: Корневая директория измерений. По умолчанию проектная.
        t_ref_k: Опорная температура (в кельвинах) для V_th_ref и μ.

    Returns:
        ``MvsgTemperatureExtractionResult`` с полным набором IdsParams,
        включая Kt, η_DIBL, n_sub.
    """
    if temperatures_c is None:
        temperatures_c = [-20.0, 25.0, 100.0]
    if not mvsg_nanohub_available(meas_root):
        raise FileNotFoundError(
            "Нужен data/measurements/variant3_mvsg/10_4231_D3086365H.zip"
        )

    bundle = ensure_mvsg_nanohub_bundle(meas_root)
    df = _load_temperature_dataset(temperatures_c, meas_root=meas_root)
    df = df[df["id_a"].abs() > 1e-5]  # отбрасываем шум
    vgs = df["vgs_v"].to_numpy(dtype=float)
    vds = df["vds_v"].to_numpy(dtype=float)
    ids = df["id_a"].to_numpy(dtype=float)
    t_k = df["temperature_c"].to_numpy(dtype=float) + 273.15

    ids_max = float(np.abs(ids).max())

    # ШАГ 1: fit @ 25 °C (опорная температура), 8 параметров без Kt/mu_exp.
    mask_ref = np.isclose(t_k - 273.15, 25.0, atol=1.0)
    if not np.any(mask_ref):
        raise ValueError("Reference temperature (25 °C) not in dataset")
    x0_room = np.array([-3.5, ids_max * 1.2, 0.6, 2.5, 0.05, 0.01, 1.3, 0.005])
    bounds_room = [
        (-6.0, -1.0),  # vth
        (ids_max * 0.3, ids_max * 3.0),  # idss
        (0.1, 3.0),    # vgs_scale
        (0.5, 15.0),   # vknee
        (0.01, 0.3),   # vsoft
        (0.0, 0.05),   # lambda
        (1.0, 3.0),    # n_sub
        (0.0, 0.05),   # dibl_eta
    ]
    res_room = minimize(
        _objective_room, x0_room,
        args=(vgs[mask_ref], vds[mask_ref], ids[mask_ref], t_k[mask_ref], t_ref_k),
        method="L-BFGS-B", bounds=bounds_room, options={"maxiter": 500},
    )
    base_x = res_room.x

    # ШАГ 2: fit Kt и mu_exp при фиксированных остальных по всем 3 температурам.
    res_t = minimize(
        _objective_temperature_only,
        np.array([-1e-3, 1.5]),
        args=(base_x, vgs, vds, ids, t_k, t_ref_k),
        method="L-BFGS-B",
        bounds=[(-3e-3, 1e-3), (0.5, 3.0)],
        options={"maxiter": 200},
    )
    x_combined = np.r_[base_x, res_t.x]

    # ШАГ 3: финальный совместный fit (10 переменных) от хорошей точки старта.
    bounds_full = bounds_room + [(-3e-3, 1e-3), (0.5, 3.0)]
    res = minimize(
        _objective_global, x_combined,
        args=(vgs, vds, ids, t_k, t_ref_k),
        method="L-BFGS-B", bounds=bounds_full, options={"maxiter": 500},
    )
    params = _build_params(res.x, t_ref_k)
    rmse_global = float(np.sqrt(res.fun))

    rmse_per_t: dict[float, float] = {}
    floor = max(1e-4, float(np.abs(ids).max()) * 1e-3)
    for t in temperatures_c:
        mask = (df["temperature_c"] == t).to_numpy()
        if not np.any(mask):
            continue
        sim = ids_dc(vgs[mask], vds[mask], params, temperature_k=float(t + 273.15))
        log_sim = np.log10(np.maximum(np.abs(sim), floor))
        log_meas = np.log10(np.maximum(np.abs(ids[mask]), floor))
        rmse_per_t[float(t)] = float(np.sqrt(np.mean((log_sim - log_meas) ** 2)))

    return MvsgTemperatureExtractionResult(
        doi=MVSG_NANOHUB_DOI,
        temperatures_c=list(temperatures_c),
        params=params,
        fit_rmse_log10=rmse_global,
        rmse_per_temperature=rmse_per_t,
        n_points=int(len(df)),
        source_zip=str(bundle),
    )


def save_mvsg_temperature_extraction(
    result: MvsgTemperatureExtractionResult,
    output_dir: Path,
) -> Path:
    """Сохранить результат в JSON и CSV-сравнение по каждой температуре."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "ids_params_temperature.json"
    json_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    rows: list[dict[str, float]] = []
    for t in result.temperatures_c:
        iv_vgs = load_mvsg_hv_iv_vgs(temperature_c=t)
        for _, r in iv_vgs.iterrows():
            vgs, vds = float(r["vgs_v"]), float(r["vds_v"])
            ids_m = float(r["id_a"])
            ids_s = float(ids_dc(vgs, vds, result.params, temperature_k=t + 273.15))
            rows.append({
                "temperature_c": t,
                "vgs_v": vgs,
                "vds_v": vds,
                "ids_meas_a": ids_m,
                "ids_model_a": ids_s,
                "rel_err_pct": 100 * abs(ids_s - ids_m) / (abs(ids_m) + 1e-12),
            })
    pd.DataFrame(rows).to_csv(
        output_dir / "model_vs_meas_all_temperatures.csv", index=False
    )
    return json_path


def default_mvsg_temperature_output_dir() -> Path:
    return project_root() / "data" / "extracted" / "mvsg_hv_temperature"
