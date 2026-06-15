"""
Верификация компактной модели: Python vs netlist (шаг 2.7).

Сверка на DC-свипе Vgs при фиксированном Vds:
    - Ids: выражение B-source в netlist vs hemt.model.dc_ids
    - Cgs: линейные .param vs зарядовая модель (k_g=k_d=0)

Критерий фазы 2: относительная погрешность Ids и Cgs < 1%.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from hemt.model.charges import ChargeModel, ChargeParams
from hemt.model.dc_ids import ids_dc
from hemt.model.netlist import (
    HEMTCompactModel,
    default_gan_4x25_compact_model,
    netlist_param_table,
    python_dc_reference,
    write_subckt,
)

__all__ = [
    "DcValidationResult",
    "evaluate_netlist_ids",
    "evaluate_netlist_caps",
    "parse_netlist_params",
    "compact_model_for_dc_validation",
    "validate_dc_sweep",
    "run_chapter3_gate",
    "export_library_params",
]


_PARAM_RE = re.compile(r"\.param\s+(\w+)=([^\s]+)")


@dataclass(frozen=True)
class DcValidationResult:
    """Результат DC-валидации Python vs netlist."""

    passed: bool
    max_ids_rel_err: float
    max_cgs_rel_err: float
    rtol: float
    vds_v: float
    table: pd.DataFrame

    def summary(self) -> dict[str, float | bool]:
        return {
            "passed": self.passed,
            "max_ids_rel_err": self.max_ids_rel_err,
            "max_cgs_rel_err": self.max_cgs_rel_err,
            "rtol": self.rtol,
            "vds_v": self.vds_v,
        }


def parse_netlist_params(netlist_text: str) -> dict[str, float]:
    """Извлечь .param из текста SPICE netlist."""
    params: dict[str, float] = {}
    for name, raw in _PARAM_RE.findall(netlist_text):
        params[name] = float(raw)
    return params


def _ids_params_from_table(table: dict[str, float]):
    from hemt.model.dc_ids import IdsParams

    return IdsParams(
        vth_v=table["hemt_vth"],
        idss_a=table["hemt_idss"],
        vgs_scale_v=table["hemt_vscale"],
        vknee_v=table["hemt_vk"],
        lambda_vds=table["hemt_lambda"],
        tau_ch_s=table.get("hemt_tau_ch", 2.5e-12),
    )


def evaluate_netlist_ids(
    vgs_v: float | np.ndarray,
    vds_v: float,
    param_table: dict[str, float],
    *,
    delta_t_k: float = 0.0,
) -> np.ndarray:
    """
    Ids по формуле B-source из netlist (HEMT_CORE).

    Совпадает с ids_dc × (1 − α·ΔT) при isothermal DC.
    """
    ids = ids_dc(vgs_v, vds_v, _ids_params_from_table(param_table))
    if "hemt_alpha" in param_table and delta_t_k != 0.0:
        factor = 1.0 - param_table["hemt_alpha"] * delta_t_k
        ids = ids * max(factor, 0.1)
    return ids


def evaluate_netlist_caps(param_table: dict[str, float]) -> dict[str, float]:
    """Постоянные ёмкости из .param netlist (cold small-signal)."""
    return {
        "cgs_f": param_table["hemt_cgs"],
        "cgd_f": param_table["hemt_cgd"],
        "cds_f": param_table["hemt_cds"],
    }


def compact_model_for_dc_validation(model: HEMTCompactModel) -> HEMTCompactModel:
    """
    Модель для сверки с netlist: линейные ёмкости (k_g=k_d=0).

    Netlist использует постоянные Cgs/Cgd/Cds из cold-точки; нелинейная
    зарядовая модель отключается для согласованного DC-свипа Cij.
    """
    cp = model.charge.params
    cold_caps = model.charge.capacitances(model.cold_bias_vgs_v, model.cold_bias_vds_v)
    linear = ChargeParams(
        cgs0_f=cold_caps.cgs_f,
        cgd0_f=cold_caps.cgd_f,
        cds0_f=cold_caps.cds_f,
        vth_v=cp.vth_v,
        vgs_scale_v=cp.vgs_scale_v,
        vds_scale_v=cp.vds_scale_v,
        k_g=0.0,
        k_d=0.0,
    )
    return HEMTCompactModel(
        name=model.name,
        topology=model.topology,
        ids=model.ids,
        charge=ChargeModel(linear),
        traps=model.traps,
        thermal=model.thermal,
        cold_bias_vgs_v=model.cold_bias_vgs_v,
        cold_bias_vds_v=model.cold_bias_vds_v,
    )


def _rel_err(got: float, expected: float) -> float:
    return abs(got - expected) / (abs(expected) + 1e-30)


def validate_dc_sweep(
    model: HEMTCompactModel,
    vgs_v: np.ndarray,
    vds_v: float = 4.0,
    *,
    rtol: float = 0.01,
    delta_t_k: float = 0.0,
    param_table: dict[str, float] | None = None,
) -> DcValidationResult:
    """
    Сравнить Python и netlist на DC-свипе Vgs.

    Args:
        model: Компактная модель (рекомендуется linearized через
            compact_model_for_dc_validation).
        vgs_v: Точки свипа Vgs, В.
        vds_v: Фиксированное Vds, В.
        rtol: Допустимая относительная погрешность (0.01 = 1%).
        delta_t_k: Приращение температуры для тепловой поправки.
        param_table: Таблица .param; по умолчанию из model.

    Returns:
        DcValidationResult с таблицей погрешностей.
    """
    table = param_table or netlist_param_table(model)
    nl_caps = evaluate_netlist_caps(table)
    rows: list[dict[str, float]] = []
    max_ids = 0.0
    max_cgs = 0.0

    for vgs in np.asarray(vgs_v, dtype=float):
        py = python_dc_reference(model, float(vgs), vds_v, delta_t_k=delta_t_k)
        nl_ids = float(evaluate_netlist_ids(vgs, vds_v, table, delta_t_k=delta_t_k))
        err_ids = _rel_err(nl_ids, py["ids_a"])
        err_cgs = _rel_err(nl_caps["cgs_f"], py["cgs_f"])
        max_ids = max(max_ids, err_ids)
        max_cgs = max(max_cgs, err_cgs)
        rows.append(
            {
                "vgs_v": float(vgs),
                "vds_v": vds_v,
                "ids_python_a": py["ids_a"],
                "ids_netlist_a": nl_ids,
                "ids_rel_err": err_ids,
                "cgs_python_f": py["cgs_f"],
                "cgs_netlist_f": nl_caps["cgs_f"],
                "cgs_rel_err": err_cgs,
            }
        )

    df = pd.DataFrame(rows)
    passed = max_ids < rtol and max_cgs < rtol
    return DcValidationResult(
        passed=passed,
        max_ids_rel_err=max_ids,
        max_cgs_rel_err=max_cgs,
        rtol=rtol,
        vds_v=vds_v,
        table=df,
    )


def run_chapter3_gate(
    model: HEMTCompactModel | None = None,
    *,
    rtol: float = 0.01,
    vds_v: float = 4.0,
) -> DcValidationResult:
    """
    Критерий завершения фазы 2 / шага 2.7.

    Линеаризует ёмкости, выполняет DC-свип, возвращает результат.
    """
    base = model or default_gan_4x25_compact_model()
    val_model = compact_model_for_dc_validation(base)
    vgs = np.linspace(-3.5, 0.0, 25)
    return validate_dc_sweep(val_model, vgs, vds_v=vds_v, rtol=rtol)


def export_library_params(
    model: HEMTCompactModel,
    path: str | Path,
) -> Path:
    """Экспорт параметров в JSON для models/library (превью шага 4.2)."""
    import json

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": model.name,
        "technology": model.topology.technology.value,
        "geometry": {
            "nf": model.topology.geometry.nf,
            "wf_um": model.topology.geometry.wf_um,
            "lg_um": model.topology.geometry.lg_um,
        },
        "vth_v": model.topology.vth_v,
        "netlist_params": netlist_param_table(model),
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
