"""
Полный цикл экстракции параметров модели из смешанных измерений.

Шаг 3.2 (раздел 4.2) — последовательность:
    1. DC (pulsed I-V) → ловушки, тепло
    2. S-параметры → деэмбеддинг, паразиты, ёмкости
    3. Гармонический баланс → Cgs, Cgd (двухтональный метод)

Источник данных: ``InstrumentRig`` (mock или реальные приборы) или каталог файлов.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hemt.core.equivalent_circuit import ParasiticElements
from hemt.extraction.capacitance import (
    CapacitanceSet,
    extract_capacitances_from_cold,
    harmonic_cap_extraction,
)
from hemt.extraction.deembedding import cold_fet_deembed
from hemt.extraction.parasitic_rlc import ParasiticExtractionResult, extract_parasitic_from_networks
from hemt.extraction.test_structures import TestStructure, load_structure_config
from hemt.extraction.thermal import ThermalFitResult, extract_thermal_combined
from hemt.extraction.traps import TrapFitResult, fit_trap_params
from hemt.io.instruments import InstrumentRig, create_mock_rig
from hemt.io.ir_data import load_ir_csv
from hemt.io.iv_data import load_iv_csv
from hemt.io.synthetic_iv import gm_dispersion_model

__all__ = [
    "PipelineStage",
    "ExtractionPipelineConfig",
    "ExtractionResult",
    "extract_all",
    "extract_from_rig",
    "extraction_to_compact_model",
    "save_extraction_result",
]


class PipelineStage(str, Enum):
    """Этапы pipeline экстракции."""

    DC_PULSED_IV = "dc_pulsed_iv"
    DC_TRAPS = "dc_traps"
    DC_THERMAL = "dc_thermal"
    SPARAMS_DEEMBED = "sparams_deembed"
    SPARAMS_PARASITIC = "sparams_parasitic"
    SPARAMS_CAPACITANCE = "sparams_capacitance"
    HB_CAPACITANCE = "hb_capacitance"


@dataclass
class ExtractionPipelineConfig:
    """Параметры полного pipeline."""

    kit: str = "gan_4x25"
    cold_vgs_v: float = -3.3
    cold_vds_v: float = 0.0
    freq_point_hz: float = 10e9
    trap_sigma_m2: float = 1.2e-20
    trap_nt_m3: float = 7e21
    thermal_alpha_per_k: float = 0.008
    include_traps: bool = True
    include_thermal: bool = True
    include_harmonic: bool = True


@dataclass
class ExtractionResult:
    """Сводный результат extract_all."""

    kit: str
    structure: TestStructure
    parasitic: ParasiticExtractionResult
    capacitance_cold: CapacitanceSet
    capacitance_hb: CapacitanceSet | None
    trap: TrapFitResult | None
    thermal: ThermalFitResult | None
    stages_completed: tuple[PipelineStage, ...]
    source: str = "mock_rig"

    def to_dataframe(self) -> pd.DataFrame:
        """Таблица всех извлечённых параметров."""
        rows: list[dict[str, Any]] = []
        pe = self.parasitic.elements
        for key, val in pe.to_dict().items():
            rows.append({"stage": "parasitic", "parameter": key, "value": val})

        for label, caps in [
            ("capacitance_cold", self.capacitance_cold),
            ("capacitance_hb", self.capacitance_hb),
        ]:
            if caps is None:
                continue
            for key, val in caps.to_dict().items():
                if key in ("cgs_f", "cgd_f", "cds_f"):
                    rows.append({"stage": label, "parameter": key, "value": val * 1e15})
                elif key != "method":
                    rows.append({"stage": label, "parameter": key, "value": val})

        if self.trap is not None:
            rows.extend(
                [
                    {"stage": "trap", "parameter": "ec_ev", "value": self.trap.params.ec_ev},
                    {"stage": "trap", "parameter": "tau_us", "value": self.trap.tau_s * 1e6},
                    {"stage": "trap", "parameter": "nt_m3", "value": self.trap.params.nt_m3},
                ]
            )
        if self.thermal is not None:
            th = self.thermal.params
            rows.extend(
                [
                    {"stage": "thermal", "parameter": "rth_K_per_W", "value": th.rth_k_per_w},
                    {"stage": "thermal", "parameter": "cth_uJ_per_K", "value": th.cth_j_per_k * 1e6},
                    {"stage": "thermal", "parameter": "tau_us", "value": th.tau_s * 1e6},
                ]
            )
        return pd.DataFrame(rows)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "kit": self.kit,
            "structure": self.structure.name,
            "stages": [s.value for s in self.stages_completed],
            "source": self.source,
        }


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _structures_dir(root: Path) -> Path:
    return root / "data" / "synthetic" / "structures"


def _cold_structure(structures_dir: Path, kit: str) -> TestStructure:
    path = structures_dir / f"{kit}_cold_fet.yaml"
    return load_structure_config(path)


def _ensure_gm_column(df: pd.DataFrame, vth_v: float) -> pd.DataFrame:
    """Добавить gm_s для экстракции ловушек, если отсутствует в CSV."""
    if "gm_s" in df.columns:
        return df
    out = df.copy()
    vgs = float(out["vgs_v"].iloc[0])
    vgse = max(vgs - vth_v, 0.05)
    idx_min = out["pulse_width_s"].idxmin()
    idx_max = out["pulse_width_s"].idxmax()
    gm_hi = float(out.loc[idx_min, "id_a"]) / vgse
    gm_lo = float(out.loc[idx_max, "id_a"]) / vgse
    tau_est = float(np.median(out["pulse_width_s"].to_numpy()))
    out["gm_s"] = gm_dispersion_model(
        out["pulse_width_s"].to_numpy(dtype=float),
        gm_hi,
        gm_lo,
        tau_est,
    )
    return out


def _load_pulsed_thermal(paths: dict[str, Path]) -> pd.DataFrame | None:
    path = paths.get("pulsed_thermal")
    if path is None or not path.is_file():
        return None
    return pd.read_csv(path)


def extract_from_rig(
    rig: InstrumentRig,
    config: ExtractionPipelineConfig | None = None,
    *,
    structures_dir: Path | None = None,
) -> ExtractionResult:
    """
    Выполнить полный pipeline на данных ``InstrumentRig``.

    Args:
        rig: Установка (mock или VISA).
        config: Параметры pipeline.
        structures_dir: Каталог YAML структур.

    Returns:
        ExtractionResult.
    """
    cfg = config or ExtractionPipelineConfig(kit=rig.config.kit)
    root = _project_root()
    st_dir = structures_dir or _structures_dir(root)
    cold_struct = _cold_structure(st_dir, cfg.kit)
    s_dir = rig.config.resolved_data_root() / "s_params"
    stages: list[PipelineStage] = []

    # --- DC: pulsed I-V ---
    pulsed_iv = rig.measure_pulsed_iv()
    stages.append(PipelineStage.DC_PULSED_IV)

    trap_res: TrapFitResult | None = None
    if cfg.include_traps:
        vth = cold_struct.vth_v if cold_struct.vth_v is not None else -2.8
        trap_df = _ensure_gm_column(pulsed_iv, vth)
        trap_res = fit_trap_params(
            trap_df,
            sigma_m2=cfg.trap_sigma_m2,
            nt_m3=cfg.trap_nt_m3,
        )
        stages.append(PipelineStage.DC_TRAPS)

    thermal_res: ThermalFitResult | None = None
    if cfg.include_thermal:
        ir_df = rig.measure_ir_transient()
        pulsed_th = _load_pulsed_thermal(rig._kit_paths)
        thermal_res = extract_thermal_combined(
            pulsed_iv=pulsed_th,
            ir_data=ir_df,
            alpha_per_k=cfg.thermal_alpha_per_k,
        )
        stages.append(PipelineStage.DC_THERMAL)

    # --- S-params ---
    nets = rig.measure_deembedding_set()
    deembed = cold_fet_deembed(nets["cold_fet"], cold_struct, s_dir)
    stages.append(PipelineStage.SPARAMS_DEEMBED)

    para = extract_parasitic_from_networks(nets["open"], nets["short"], nets["cold_fet"])
    stages.append(PipelineStage.SPARAMS_PARASITIC)

    caps_cold = extract_capacitances_from_cold(
        deembed.intrinsic,
        vgs_v=cfg.cold_vgs_v,
        vds_v=cfg.cold_vds_v,
        freq_point_hz=cfg.freq_point_hz,
    )
    stages.append(PipelineStage.SPARAMS_CAPACITANCE)

    # --- HB ---
    caps_hb: CapacitanceSet | None = None
    if cfg.include_harmonic:
        tones = rig.measure_harmonic_tones()
        caps_hb = harmonic_cap_extraction(
            tones,
            vgs_v=cfg.cold_vgs_v,
            vds_v=cfg.cold_vds_v,
        )
        stages.append(PipelineStage.HB_CAPACITANCE)

    return ExtractionResult(
        kit=cfg.kit,
        structure=cold_struct,
        parasitic=para,
        capacitance_cold=caps_cold,
        capacitance_hb=caps_hb,
        trap=trap_res,
        thermal=thermal_res,
        stages_completed=tuple(stages),
        source=rig.config.mode.value,
    )


def extract_all(
    kit: str = "gan_4x25",
    *,
    data_root: str | Path | None = None,
    rig: InstrumentRig | None = None,
    config: ExtractionPipelineConfig | None = None,
) -> ExtractionResult:
    """
    Полный pipeline экстракции (глава 4.2).

    Args:
        kit: Префикс набора данных (gan_4x25).
        data_root: Корень data/synthetic.
        rig: Готовая установка; если None — создаётся mock.
        config: Параметры pipeline.

    Returns:
        ExtractionResult.
    """
    cfg = config or ExtractionPipelineConfig(kit=kit)
    cfg = ExtractionPipelineConfig(
        kit=kit,
        cold_vgs_v=cfg.cold_vgs_v,
        cold_vds_v=cfg.cold_vds_v,
        freq_point_hz=cfg.freq_point_hz,
        trap_sigma_m2=cfg.trap_sigma_m2,
        trap_nt_m3=cfg.trap_nt_m3,
        thermal_alpha_per_k=cfg.thermal_alpha_per_k,
        include_traps=cfg.include_traps,
        include_thermal=cfg.include_thermal,
        include_harmonic=cfg.include_harmonic,
    )
    if rig is None:
        root = Path(data_root) if data_root else _project_root() / "data" / "synthetic"
        rig = create_mock_rig(kit, data_root=root)
    try:
        return extract_from_rig(rig, cfg)
    finally:
        rig.close()


def extract_from_files(
    kit: str,
    data_root: str | Path,
    config: ExtractionPipelineConfig | None = None,
) -> ExtractionResult:
    """Pipeline из файлов без InstrumentRig (то же, что mock)."""
    return extract_all(kit, data_root=data_root, config=config)


def extraction_to_compact_model(result: ExtractionResult):
    """
    Собрать ``HEMTCompactModel`` из результатов экстракции.

    Returns:
        HEMTCompactModel (шаг 2.6).
    """
    from hemt.model.netlist import compact_model_from_extraction
    from hemt.model.traps import distributed_trap_from_fit
    from hemt.model.thermal import thermal_from_fit

    traps = distributed_trap_from_fit(result.trap) if result.trap else None
    thermal = thermal_from_fit(result.thermal) if result.thermal else None
    st_path = _structures_dir(_project_root()) / f"{result.kit}_cold_fet.yaml"
    return compact_model_from_extraction(
        st_path,
        result.parasitic.elements,
        capacitances=result.capacitance_cold,
        traps=traps,
        thermal=thermal,
    )


def save_extraction_result(
    result: ExtractionResult,
    path: str | Path,
) -> Path:
    """Сохранить результат экстракции в JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": result.summary_dict(),
        "parasitic": result.parasitic.elements.to_dict(),
        "capacitance_cold": result.capacitance_cold.to_dict(),
        "capacitance_hb": result.capacitance_hb.to_dict() if result.capacitance_hb else None,
        "trap": result.trap.to_dict() if result.trap else None,
        "thermal": result.thermal.to_dict() if result.thermal else None,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
