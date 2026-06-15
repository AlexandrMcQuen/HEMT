"""
Экстракция Ids-параметров из MVSG-HV nanoHUB (doi:10.4231/D3086365H).

Полный extract_all (S-params, traps) на этом датасете невозможен — нет open/short/cold
с одного fixture. Здесь подгоняется наша Ids-модель по реальным IV @ 25°C.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hemt.io.mvsg_nanohub import (
    MVSG_NANOHUB_DOI,
    load_mvsg_hv_iv_vds,
    load_mvsg_hv_iv_vgs,
    mvsg_nanohub_available,
)
from hemt.model.dc_ids import IdsParams, ids_dc
from hemt.paths import project_root

__all__ = ["MvsgIdsExtractionResult", "extract_mvsg_hv_ids", "save_mvsg_extraction"]


@dataclass
class MvsgIdsExtractionResult:
    """Результат подгонки Ids по MVSG-HV."""

    doi: str
    temperature_c: float
    params: IdsParams
    fit_rmse_a: float
    ids_max_meas_a: float
    n_points: int
    source_zip: str

    def to_dict(self) -> dict[str, Any]:
        p = asdict(self.params)
        return {
            "doi": self.doi,
            "temperature_c": self.temperature_c,
            "ids_params": p,
            "fit_rmse_a": self.fit_rmse_a,
            "ids_max_meas_a": self.ids_max_meas_a,
            "n_points": self.n_points,
            "source_zip": self.source_zip,
            "note": "Подгонка hemt.model.dc_ids; не параметры Verilog-A MVSG из params.txt",
        }


def _fit_ids_2d(vgs: np.ndarray, vds: np.ndarray, ids: np.ndarray, *, vth_guess: float = -4.0):
    from hemt.pipeline.comprehensive_report import _fit_ids_2d

    return _fit_ids_2d(vgs, vds, ids, vth_guess=vth_guess)


def extract_mvsg_hv_ids(
    *,
    temperature_c: float = 25.0,
    meas_root: Path | None = None,
) -> MvsgIdsExtractionResult:
    if not mvsg_nanohub_available(meas_root):
        raise FileNotFoundError(
            "Нужен data/measurements/variant3_mvsg/10_4231_D3086365H.zip"
        )
    from hemt.io.mvsg_nanohub import ensure_mvsg_nanohub_bundle

    bundle = ensure_mvsg_nanohub_bundle(meas_root)
    iv_vgs = load_mvsg_hv_iv_vgs(temperature_c=temperature_c, root=meas_root)
    vgs_pick = (-12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0)
    iv_vds = load_mvsg_hv_iv_vds(temperature_c=temperature_c, positive_vds=True, root=meas_root)
    iv_vds = iv_vds[iv_vds["vgs_v"].isin(vgs_pick)]

    combined = pd.concat(
        [iv_vgs[["vgs_v", "vds_v", "id_a"]], iv_vds[["vgs_v", "vds_v", "id_a"]]],
        ignore_index=True,
    ).drop_duplicates(subset=["vgs_v", "vds_v"])

    params, rmse = _fit_ids_2d(
        combined["vgs_v"].to_numpy(),
        combined["vds_v"].to_numpy(),
        combined["id_a"].to_numpy(),
        vth_guess=-4.0,
    )
    return MvsgIdsExtractionResult(
        doi=MVSG_NANOHUB_DOI,
        temperature_c=temperature_c,
        params=params,
        fit_rmse_a=rmse,
        ids_max_meas_a=float(combined["id_a"].abs().max()),
        n_points=len(combined),
        source_zip=str(bundle),
    )


def save_mvsg_extraction(result: MvsgIdsExtractionResult, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "ids_params.json"
    path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    # CSV для отчётов: meas vs model
    from hemt.io.mvsg_nanohub import load_mvsg_hv_iv_vgs

    iv = load_mvsg_hv_iv_vgs(temperature_c=result.temperature_c)
    rows = []
    for _, r in iv.iterrows():
        vgs, vds = float(r["vgs_v"]), float(r["vds_v"])
        ids_m = float(r["id_a"])
        ids_s = float(ids_dc(vgs, vds, result.params))
        rows.append(
            {
                "vgs_v": vgs,
                "vds_v": vds,
                "ids_meas_a": ids_m,
                "ids_model_a": ids_s,
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "iv_vgs_fit_preview.csv", index=False)
    return path


def default_mvsg_output_dir() -> Path:
    return project_root() / "data" / "extracted" / "mvsg_hv"
